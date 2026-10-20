#!/usr/bin/env bash
set -e

# 1. Build all targets first (while GPU clocks are unlocked)
echo "[1/4] Building all CUDA targets..."
cmake -B build
cmake --build build -j$(nproc)

mkdir -p logs/ncu

# 2. Lock GPU clocks to 1245 MHz (auto-unlocks on script exit or Ctrl+C)
cleanup() {
    echo ""
    echo "[Cleanup] Resetting GPU clocks to default..."
    sudo nvidia-smi -rgc || true
}
trap cleanup EXIT

echo "[2/4] Locking RTX 3050 Mobile SM clocks to 1245 MHz..."
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1245,1245

# 3. Profile all compiled SGEMM executables in ./build/apps/
METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed"

echo "[3/4] Running Nsight Compute sweep across ./build/apps/ binaries..."
for bin in $(find ./build/apps -maxdepth 1 -type f -executable | sort); do
    name=$(basename "$bin")
    # Skip non-SGEMM binaries like saxpy or sax
    if [[ "$name" == sax* || "$name" == main* ]]; then
        echo "  -> Skipping non-SGEMM binary: $name"
        continue
    fi

    echo "============================================================"
    echo "  Profiling: $name (N=4096)"
    echo "============================================================"
    sudo ncu \
        --metrics "$METRICS" \
        --clock-control none \
        -f -o "logs/ncu/${name}_4096" \
        "$bin"

    # Export clean CSV from the saved report
    sudo ncu --import "logs/ncu/${name}_4096.ncu-rep" --csv > "logs/ncu/${name}_4096.csv"
    sudo chown "$USER:$USER" "logs/ncu/${name}_4096.ncu-rep" "logs/ncu/${name}_4096.csv"
    sleep 2 # Brief thermal cooldown between kernels
done

# 4. Parse CSVs, print Write-up #1 Markdown table, and plot Empirical Roofline
echo "[4/4] Computing Roofline metrics and generating plot..."
python3 - << 'PYEOF'
import csv, glob, os
import numpy as np
import matplotlib.pyplot as plt

FLOPS_4096 = 2.0 * (4096 ** 3) # 137,438,953,472 FLOPs
PEAK_GFLOPS = 5079.04          # 16 SMs * 128 FP32 * 2 * 1.24 GHz
PEAK_BW_GBS = 192.0            # 192 GB/s GDDR6

def to_seconds(val, unit):
    scale = {"second": 1.0, "msecond": 1e-3, "usecond": 1e-6, "nsecond": 1e-9}
    return val * scale.get(unit, 1.0)

def to_bytes(val, unit):
    scale = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
    return val * scale.get(unit, 1.0)

results = []

for path in sorted(glob.glob("logs/ncu/*_4096.csv")):
    bin_name = os.path.basename(path).replace("_4096.csv", "")
    kernels = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line for line in f if line.startswith('"ID"') or (line.startswith('"') and ',' in line)]
        reader = csv.DictReader(lines)
        for row in reader:
            kname = row.get("Kernel Name", "unknown").split("(")[0]
            key = f"{bin_name} [{kname}]" if "cublas" in kname.lower() or "ampere" in kname.lower() else bin_name
            mname = row.get("Metric Name", "")
            munit = row.get("Metric Unit", "")
            raw_val = row.get("Metric Value", "0").replace(",", "")
            try:
                val = float(raw_val)
            except ValueError:
                continue
            kernels.setdefault(key, {})[mname] = (val, munit)

    for klabel, m in kernels.items():
        if "gpu__time_duration.sum" not in m:
            continue
        t_sec = to_seconds(*m["gpu__time_duration.sum"])
        r_bytes = to_bytes(*m.get("dram__bytes_read.sum", (0.0, "byte")))
        w_bytes = to_bytes(*m.get("dram__bytes_write.sum", (0.0, "byte")))
        l2_hit = m.get("lts__t_sector_hit_rate.pct", (0.0, "%"))[0]
        sm_pct = m.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", (0.0, "%"))[0]

        total_bytes = r_bytes + w_bytes
        t_ms = t_sec * 1e3
        dram_gbs = (total_bytes / 1e9) / t_sec if t_sec > 0 else 0.0
        ai = FLOPS_4096 / total_bytes if total_bytes > 0 else 0.0
        gflops = (FLOPS_4096 / 1e9) / t_sec if t_sec > 0 else 0.0
        pct_peak = (gflops / PEAK_GFLOPS) * 100.0

        results.append((klabel, t_ms, total_bytes / 1e9, dram_gbs, l2_hit, ai, gflops, pct_peak))

# Sort by Achieved GFLOP/s ascending so progression order is automatic
results.sort(key=lambda x: (x[6], x[5]))

print("\n### Gate 1 Empirical Roofline Table (N = 4096, Locked @ 1245 MHz)\n")
print("| Kernel | Duration (ms) | DRAM Total (GB) | DRAM BW (GB/s) | L2 Hit (%) | Empirical AI (FLOPs/B) | Achieved (GFLOP/s) | % Peak FP32 |")
print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for r in results:
    print(f"| **{r[0]}** | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f}% | {r[5]:.2f} | **{r[6]:.1f}** | {r[7]:.1f}% |")

# Save summary CSV
with open("logs/ncu/gate1_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Kernel", "Duration_ms", "DRAM_GB", "DRAM_BW_GBs", "L2_Hit_Pct", "Empirical_AI_FLOPs_B", "GFLOPs", "Pct_Peak"])
    w.writerows(results)

# Plot Roofline
if results:
    ai_range = np.logspace(-1, 2.5, 500)
    roofline = np.minimum(PEAK_BW_GBS * ai_range, PEAK_GFLOPS)
    ridge = PEAK_GFLOPS / PEAK_BW_GBS

    plt.figure(figsize=(11, 6.5), dpi=150)
    plt.loglog(ai_range, roofline, 'k-', lw=2.5, label=f'RTX 3050 Mobile Ceiling ({PEAK_GFLOPS:.0f} GFLOP/s, {PEAK_BW_GBS:.0f} GB/s)')
    plt.axvline(ridge, color='gray', ls='--', alpha=0.7, label=f'Ridge Point ({ridge:.1f} FLOPs/B)')

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(results)))
    for (r, c) in zip(results, colors):
        plt.scatter(r[5], r[6], color=c, s=95, zorder=5, edgecolors='black')
        plt.annotate(r[0], (r[5], r[6]), textcoords="offset points", xytext=(6, -4), fontsize=8.5, weight='bold')

    plt.title("Empirical FP32 SGEMM Roofline — NVIDIA RTX 3050 Mobile (GA107 @ 1245 MHz)", fontsize=12, weight='bold')
    plt.xlabel("Empirical Operational Intensity (FLOPs / DRAM Byte)", fontsize=11)
    plt.ylabel("Achieved Compute Throughput (GFLOP/s)", fontsize=11)
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("rtx3050_fp32_roofline.png")
    print("\nSaved logs/ncu/gate1_summary.csv and rtx3050_fp32_roofline.png!")
PYEOF
