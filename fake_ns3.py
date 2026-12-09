"""Fake ns-3 speaking the bridge protocol, to test the Python pipeline without ns-3."""
import argparse, random, socket
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); ap.add_argument("--episode", type=int, default=1)
ap.add_argument("--steps", type=int, default=60); ap.add_argument("--tag", default=""); a = ap.parse_args()
rnd = random.Random(a.episode)
cols = ["slice_id","number_ue","arrival_rate_bps","ema_throughput_bps","avg_mcs","overload_ratio","buffer_occupancy_ratio",
        "avg_network_delay_ms","delivery_efficiency","throughput_bps"]
s = socket.create_connection(("127.0.0.1", a.port)); f = s.makefile("rw", newline="\n")
f.write("HEADER " + ",".join(cols) + "\n")
base = [300 + rnd.randint(0, 100), 80, 5]; cap = [400, 120, 20]
share = [1/3] * 3; backlog = [0.0] * 3; cum = [[0, 0, 0] for _ in range(3)]
for t in range(a.steps):
    rows = []
    for i in range(3):
        tx = base[i]; avail = tx + backlog[i]; rx = min(avail, cap[i] * share[i] * 3); backlog[i] = avail - rx
        it = rx * (0.95 if backlog[i] < 50 else 0.3)
        cum[i][0] += tx; cum[i][1] += int(rx); cum[i][2] += int(it)
        rows.append([i, 5, base[i] * 1e4, rx * 1e4, 15, backlog[i] / 100, min(backlog[i] / 1000, 1), 3 + backlog[i] / 20, rx / max(tx, 1), rx * 1e4])
    msg = "OBS %d %d\n" % (500 + 20 * t, int(t == a.steps - 1))
    for i in range(3): msg += "CUM %d %d %d %d\n" % (i, *cum[i])
    msg += "ROWS\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows) + "END\n"
    f.write(msg); f.flush()
    if t == a.steps - 1: break
    line = f.readline()
    if not line: break
    share = [float(x) for x in line.split()[1:4]]

if a.tag:
    import os
    os.makedirs("CSV_" + a.tag, exist_ok=True)
    open("CSV_%s/simulation_%d.csv" % (a.tag, a.episode), "w").write("fake,csv\n1,2\n")