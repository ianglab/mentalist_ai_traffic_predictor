#!/usr/bin/env python3
from datetime import datetime
import argparse
import signal
import sys
import time
import os
import redis

# lib/ is the shared RIC xApp framework one level up (xApps/python/lib), not
# part of mentalist itself.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib.xAppBase import xAppBase

DBAAS_HOST = os.environ.get("DBAAS_HOST", "dbaas")
DBAAS_PORT = int(os.environ.get("DBAAS_PORT", "6379"))
# Per-UE state lives a little longer than one report period, so a control /
# ML xApp doing a plain HGETALL doesn't race the next indication.
KPM_USER_TTL_SECONDS = 5
KPM_USERS_CHANNEL = "kpm:users:updates"

# Style 3 doesn't support test conditions on this RAN sim yet, so this
# always-true condition is just a vehicle to get every UE's ID back --
# see kpm_mon_xapp.py's own Style 3 branch for the same trick.
DISCOVERY_METRIC = 'DRB.RlcDelayUl'
DISCOVERY_MATCHING_CONDS = [{'matchingCondChoice': ('testCondInfo', {'testType': ('ul-rSRP', 'true'), 'testExpr': 'lessthan', 'testValue': ('valueInt', 1000)})}]


class MyXapp(xAppBase):
    def __init__(self, config, http_server_port, rmr_port):
        super(MyXapp, self).__init__(config, http_server_port, rmr_port)
        self.r = redis.Redis(host=DBAAS_HOST, port=DBAAS_PORT, decode_responses=True)

    def _publish_user_state(self, e2_node_id, ue_id, meas_dict, timestamp):
        # Same schema mentalist_xapp.py already consumes (see its README's
        # "Redis schema" section): a hash per UE plus a pub/sub nudge.
        key = f"kpm:user:{e2_node_id}:{ue_id}"
        mapping = {
            "serving_cell": e2_node_id,
            "ts": timestamp,
            "ts_epoch": time.time(),
        }
        for metric_name, values in (meas_dict or {}).items():
            if values:
                mapping[metric_name] = values[-1]
        try:
            pipe = self.r.pipeline()
            pipe.hset(key, mapping={k: ("" if v is None else v) for k, v in mapping.items()})
            pipe.expire(key, KPM_USER_TTL_SECONDS)
            pipe.sadd("kpm:users:all", f"{e2_node_id}:{ue_id}")
            pipe.publish(KPM_USERS_CHANNEL, f"{e2_node_id}:{ue_id}")
            pipe.execute()
        except redis.RedisError as e:
            print(f"WARN: failed to publish user state for ue={ue_id} to dbaas: {e}")

    def _discovery_callback(self, discovered_ue_ids, agent, sub, hdr, msg):
        meas_data = self.e2sm_kpm.extract_meas_data(msg)
        for ue_meas_id in meas_data.get("ueMeasData", {}).keys():
            discovered_ue_ids.add(int(ue_meas_id))

    def discover_registered_ue_ids(self, e2_node_id, discovery_window):
        """Briefly subscribes Style 3 (dummy always-true condition) against
        e2_node_id to learn which UEs are currently registered on the cell,
        then tears the subscription down. Style 5 (unlike Style 3/4) can only
        report on UE IDs it is explicitly given, so this discovery pass is
        what supplies that list.
        """
        discovered_ue_ids = set()
        callback = lambda agent, sub, hdr, msg: self._discovery_callback(discovered_ue_ids, agent, sub, hdr, msg)

        print(f"Discovering UEs registered on {e2_node_id} (Style 3, {discovery_window}s window)...")
        self.e2sm_kpm.subscribe_report_service_style_3(e2_node_id, 1000, DISCOVERY_MATCHING_CONDS, DISCOVERY_METRIC, 1000, callback)
        time.sleep(discovery_window)
        self.unsubscribe_by_e2_node_id(e2_node_id)

        print(f"Discovered UE(s) on {e2_node_id}: {sorted(discovered_ue_ids)}")
        return sorted(discovered_ue_ids)

    def my_subscription_callback(self, e2_node_id, subscription_id, indication_hdr, indication_msg):
        print("\nRIC Indication Received from {} for Subscription ID: {}, KPM Report Style: 5".format(e2_node_id, subscription_id))

        indication_hdr = self.e2sm_kpm.extract_hdr_info(indication_hdr)
        meas_data = self.e2sm_kpm.extract_meas_data(indication_msg)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        print("-ColletStartTime: ", indication_hdr.get('colletStartTime', 'N/A'))

        for ue_meas_id, ue_meas in meas_data.get("ueMeasData", {}).items():
            print("--UE_id: {}".format(ue_meas_id))
            ue_meas_dict = ue_meas.get("measData", {})
            for metric_name, values in ue_meas_dict.items():
                print("---Metric: {}, Value: {}".format(metric_name, values))
            self._publish_user_state(e2_node_id, ue_meas_id, ue_meas_dict, timestamp)

    def _subscribe_ue_ids(self, e2_node_id, ue_ids, metric_names, report_period, granul_period, subscription_callback):
        """(Re)opens the single Style 5 subscription against e2_node_id for
        ue_ids, padding with a dummy ID if needed (Style 5 requires at least
        two). Caller must have already torn down any previous Style 5
        subscription on e2_node_id -- discover_registered_ue_ids() does this
        as a side effect of its own teardown, see start()."""
        ue_ids = list(ue_ids)
        if len(ue_ids) < 2:
            dummyUeId = ue_ids[0] + 1 if ue_ids else 1
            ue_ids.append(dummyUeId)
            print(f"INFO: Style 5 requires at least two UE IDs -> added dummy UeID: {dummyUeId}")
        print(f"Subscribe to E2 node ID: {e2_node_id}, RAN func: e2sm_kpm, Report Style: 5, UE_ids: {ue_ids}, metrics: {metric_names}")
        self.e2sm_kpm.subscribe_report_service_style_5(e2_node_id, report_period, ue_ids, metric_names, granul_period, subscription_callback)

    @xAppBase.start_function
    def start(self, e2_node_id, metric_names, discovery_window, ue_check_period):
        report_period = 1000
        granul_period = 1000
        subscription_callback = lambda agent, sub, hdr, msg: self.my_subscription_callback(agent, sub, hdr, msg)

        ue_ids = self.discover_registered_ue_ids(e2_node_id, discovery_window)
        if not ue_ids:
            raise SystemExit(f"No UEs registered on {e2_node_id}; aborting.")
        self._subscribe_ue_ids(e2_node_id, ue_ids, metric_names, report_period, granul_period, subscription_callback)

        # Style 5 only reports on UE IDs given at subscribe time, so a UE
        # attaching later needs a fresh subscription. Must resubscribe even
        # when the UE list hasn't changed, since discover_registered_ue_ids()
        # tears down (node-scoped) the live Style 5 subscription too.
        while self.running:
            for _ in range(int(ue_check_period)):
                if not self.running:
                    return
                time.sleep(1)

            discovered = self.discover_registered_ue_ids(e2_node_id, discovery_window)
            if discovered:
                new_ue_ids = [u for u in discovered if u not in ue_ids]
                dropped_ue_ids = [u for u in ue_ids if u not in discovered]
                if new_ue_ids:
                    print(f"New UE(s) detected on {e2_node_id}: {new_ue_ids}")
                if dropped_ue_ids:
                    print(f"UE(s) no longer registered on {e2_node_id}: {dropped_ue_ids}")
                if not new_ue_ids and not dropped_ue_ids:
                    print(f"UE list on {e2_node_id} is up-to-date")
                ue_ids = discovered
            else:
                print(f"WARN: no UEs discovered on {e2_node_id} this round; keeping previous UE_ids: {ue_ids}")

            self._subscribe_ue_ids(e2_node_id, ue_ids, metric_names, report_period, granul_period, subscription_callback)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='KPM Report Style 5 xApp, feeding UE-level metrics for UEs registered on a cell to mentalist')
    parser.add_argument("--config", type=str, default='', help="xApp config file path")
    parser.add_argument("--http_server_port", type=int, default=8092, help="HTTP server listen port")
    parser.add_argument("--rmr_port", type=int, default=4562, help="RMR port")
    parser.add_argument("--e2_node_id", type=str, default='gnbd_001_001_00019b_2', help="E2 Node ID")
    parser.add_argument("--ran_func_id", type=int, default=2, help="RAN function ID")
    parser.add_argument("--metrics", type=str, default='DRB.RlcSduDelayDl,DRB.UEThpDl,DRB.UEThpUl,DRB.RlcSduTransmittedVolumeDL,DRB.RlcSduTransmittedVolumeUL,DRB.AirIfDelayUl,DRB.RlcDelayUl', help="Metrics name as comma-separated string (defaults to mentalist's UE_METRICS)")
    parser.add_argument("--discovery_window", type=float, default=5.0, help="Seconds to spend discovering registered UEs (Style 3) before opening the Style 5 subscription")
    parser.add_argument("--ue_check_period", type=float, default=30.0, help="Seconds between re-discovering registered UEs and refreshing the Style 5 subscription, so UEs that attach after startup get picked up")

    args = parser.parse_args()
    config = args.config
    e2_node_id = args.e2_node_id
    ran_func_id = args.ran_func_id
    metrics = args.metrics.split(",")
    discovery_window = args.discovery_window
    ue_check_period = args.ue_check_period

    myXapp = MyXapp(config, args.http_server_port, args.rmr_port)
    myXapp.e2sm_kpm.set_ran_func_id(ran_func_id)

    signal.signal(signal.SIGQUIT, myXapp.signal_handler)
    signal.signal(signal.SIGTERM, myXapp.signal_handler)
    signal.signal(signal.SIGINT, myXapp.signal_handler)

    myXapp.start(e2_node_id, metrics, discovery_window, ue_check_period)
