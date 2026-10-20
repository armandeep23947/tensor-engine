import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# GPU CONFIGURATION
# ============================================================

GPU_NAME = "NVIDIA RTX 3050 Laptop GPU"

# Your measured clock frequency
CLOCK_MHZ = 1245

# Theoretical FP32 peak throughput at 1245 MHz.
# RTX 3050 Laptop GPU: 2048 FP32 CUDA cores.
# FP32 peak = 2048 cores * 2 FLOPs/cycle * clock frequency
#
# This assumes all 2048 CUDA cores operate at the locked clock.
# Verify this assumption against your GPU's specifications.

CUDA_CORES = 2048
FLOPS_PER_CORE_PER_CYCLE = 2

PEAK_FP32_GFLOPS = (
    CUDA_CORES
    * FLOPS_PER_CORE_PER_CYCLE
    * CLOCK_MHZ
    / 1000
)

# Theoretical DRAM bandwidth in GB/s.
# Replace with your GPU's specified or independently measured
# sustainable bandwidth if you have that value.
#
# This is a configurable reference, NOT a measurement from your table.

PEAK_DRAM_BW_GBS = 200.0

# ============================================================
# EMPIRICAL DATA: N = 4096
# ============================================================

kernels = [
    "sgemm",
    "sgemm_tiling",
    "sgemm_2d_tiling",
    "l2_swizzle",
    "sgemm_dbuffer_async",
    "vectorize_smem_gmem",
    "sgemm_double_buffer",
    "sgemm_transpose",
    "async_withoutTranspose",
]

duration_ms = np.array([
    328.03,
    113.43,
    73.79,
    61.21,
    58.60,
    55.17,
    48.91,
    48.69,
    46.94,
])

dram_bw_gbs = np.array([
    54.17,
    40.79,
    31.80,
    18.73,
    40.04,
    42.54,
    47.98,
    48.19,
    49.99,
])

l2_hit_percent = np.array([
    48.58,
    47.28,
    52.73,
    77.04,
    48.42,
    48.36,
    48.30,
    48.37,
    65.17,
])

arithmetic_intensity = np.array([
    7.74,
    29.70,
    58.57,
    119.86,
    58.57,
    58.57,
    58.57,
    58.57,
    58.57,
])

achieved_gflops = np.array([
    419.0,
    1211.7,
    1862.6,
    2245.4,
    2345.4,
    2491.2,
    2810.0,
    2822.7,
    2928.0,
])

peak_percent = np.array([
    8.2,
    23.9,
    36.7,
    44.2,
    46.2,
    49.0,
    55.3,
    55.6,
    57.6,
])

# ============================================================
# ROOFLINE MODEL
# ============================================================

# Operational intensity range for the theoretical curve.
AI = np.logspace(-1, 3, 1000)

# Memory-bound performance: AI * peak DRAM bandwidth
memory_roof = AI * PEAK_DRAM_BW_GBS

# Compute-bound performance: peak FP32 throughput
compute_roof = np.full_like(AI, PEAK_FP32_GFLOPS)

# Roofline is the minimum of the memory and compute roofs.
roofline = np.minimum(memory_roof, compute_roof)

# Ridge point: arithmetic intensity where both roofs intersect.
ridge_point = PEAK_FP32_GFLOPS / PEAK_DRAM_BW_GBS

# ============================================================
# PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(15, 9))

# Theoretical Roofline
ax.loglog(
    AI,
    roofline,
    linewidth=2.5,
    label="Theoretical Roofline",
)

# Separate memory and compute ceilings for clarity
ax.loglog(
    AI,
    memory_roof,
    linestyle="--",
    linewidth=1.5,
    alpha=0.7,
    label="DRAM bandwidth ceiling",
)

ax.axhline(
    PEAK_FP32_GFLOPS,
    linestyle="--",
    linewidth=1.5,
    alpha=0.7,
    label="FP32 compute ceiling",
)

# Ridge point
ax.axvline(
    ridge_point,
    linestyle=":",
    linewidth=1.5,
    alpha=0.8,
    label=f"Ridge point: {ridge_point:.2f} FLOPs/byte",
)

# Plot empirical kernel performance.
# Different markers distinguish the two main categories.
colors = plt.cm.viridis(
    np.linspace(0, 1, len(kernels))
)

for i, kernel in enumerate(kernels):
    ax.scatter(
        arithmetic_intensity[i],
        achieved_gflops[i],
        s=110,
        color=colors[i],
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
    )

    # Label each kernel.
    # Small offsets improve readability.
    offset_x = 1.08
    offset_y = 1.04 if i % 2 == 0 else 0.94

    ax.annotate(
        kernel,
        (
            arithmetic_intensity[i],
            achieved_gflops[i],
        ),
        xytext=(
            arithmetic_intensity[i] * offset_x,
            achieved_gflops[i] * offset_y,
        ),
        fontsize=8.5,
        arrowprops=dict(
            arrowstyle="-",
            linewidth=0.6,
            alpha=0.5,
        ),
    )

# ============================================================
# AXES AND FORMATTING
# ============================================================

ax.set_xlabel(
    "Arithmetic Intensity (FLOPs / Byte)",
    fontsize=12,
)

ax.set_ylabel(
    "Achieved Performance (GFLOP/s)",
    fontsize=12,
)

ax.set_title(
    f"Empirical Roofline Analysis — {GPU_NAME}\n"
    f"N = 4096 | Locked Clock = {CLOCK_MHZ} MHz",
    fontsize=15,
    pad=15,
)

ax.set_xlim(0.1, 1000)
ax.set_ylim(10, PEAK_FP32_GFLOPS * 1.25)

ax.grid(
    True,
    which="both",
    linestyle=":",
    linewidth=0.6,
    alpha=0.6,
)

ax.legend(
    loc="lower right",
    fontsize=9,
)

# Annotate the hardware configuration.
config_text = (
    f"Assumed FP32 peak: {PEAK_FP32_GFLOPS:.1f} GFLOP/s\n"
    f"Reference DRAM BW: {PEAK_DRAM_BW_GBS:.1f} GB/s\n"
    f"Ridge point: {ridge_point:.2f} FLOPs/byte"
)

ax.text(
    0.02,
    0.97,
    config_text,
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        alpha=0.85,
    ),
)

plt.tight_layout()

# Save outputs
plt.savefig(
    "roofline_N4096.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    "roofline_N4096.pdf",
    bbox_inches="tight",
)

plt.show()

print("\n========== ROOFLINE SUMMARY ==========")
print(f"GPU: {GPU_NAME}")
print(f"Locked clock: {CLOCK_MHZ} MHz")
print(f"Assumed FP32 peak: {PEAK_FP32_GFLOPS:.2f} GFLOP/s")
print(f"Reference DRAM bandwidth: {PEAK_DRAM_BW_GBS:.2f} GB/s")
print(f"Ridge point: {ridge_point:.2f} FLOPs/byte")

print("\nKernel performance:")
for i, kernel in enumerate(kernels):
    print(
        f"{kernel:25s} "
        f"AI={arithmetic_intensity[i]:7.2f} FLOPs/B  "
        f"Performance={achieved_gflops[i]:8.1f} GFLOP/s"
    )

print("\nSaved: roofline_N4096.png")
print("Saved: roofline_N4096.pdf")
