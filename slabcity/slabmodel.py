"""Energy, area, printing and containment model behind the Slab City paper.

Standard library only. Every input is a named constant here; the paper lists the
same inputs in Appendix A. Slab figures are estimates: no slab exists to measure.
"""
import math

# --- Reference model: dense 70B, Llama-70B type --------------------------------
WEIGHTS = 70e9
LAYERS, KV_HEADS, HEAD_DIM = 80, 8, 128
HIDDEN = 8192
SLAB_WEIGHT_BITS = 4
CONTEXT = 1024                      # tokens of KV cache in the slab estimate

# --- Published measurements ----------------------------------------------------
HBM_J_PER_BIT = 3.97e-12            # O'Connor 2017
GPU_J_BATCH1 = 33.0                 # Yang & Armour 2026: 70B, 16-bit, 8x H100
GPU_WEIGHT_BITS = 16
QWEN32B = {512: 0.151, 128: 0.209}  # J/token by batch, Chung 2026, B200
QWEN32B_WEIGHTS = 32.8e9
BITROM_OPS_PER_J = 20.8e12          # BitROM 2025: 65 nm, 0.6 V, 1.5b x 4b
HC1_W, HC1_TOKENS_S, HC1_WEIGHTS = 200.0, 17000.0, 8e9   # vendor figures
FAB_J_PER_WAFER = {130: 7.04e9, 28: 12.11e9}   # Bol 2011 (28 uses its 32 nm value)

# --- Assumptions ---------------------------------------------------------------
VOLTS = {130: 1.2, 65: 1.0, 28: 0.9, 6: 0.75}
GATE_PITCH_NM = {130: 319, 65: 220, 28: 117, 6: 57}
ROM_BITS_MM2 = {130: 4967e3 / 4, 65: 4967e3, 28: 19660e3}
WAFER_MM2 = math.pi * 150 ** 2
AREA_FACTOR = 2                     # ROM plus an equal area of memory, periphery
COOLING_W_CM2 = 10.0
BITS_PER_TOKEN = 17
NODES = (130, 65, 28)
DAY = 86400.0

# --- GPU baseline --------------------------------------------------------------
GPU_J_FULL = QWEN32B[512] * WEIGHTS / QWEN32B_WEIGHTS
GPU_J_128 = QWEN32B[128] * WEIGHTS / QWEN32B_WEIGHTS
HBM_FLOOR_J = WEIGHTS * GPU_WEIGHT_BITS * HBM_J_PER_BIT
KAPPA = GPU_J_BATCH1 / HBM_FLOOR_J  # measured energy / weight-read energy


def gpu_energy(batch):
    """J per token on GPUs at a given batch size (Eq. 1)."""
    return GPU_J_FULL + (GPU_J_BATCH1 - GPU_J_FULL) / batch


def kv_bits(context):
    """KV-cache bits read per generated token, 16-bit values."""
    return 2 * LAYERS * KV_HEADS * HEAD_DIM * 16 * context


def kv_energy(context=CONTEXT):
    return kv_bits(context) * HBM_J_PER_BIT


# --- Slab ----------------------------------------------------------------------
def weight_energy(node, volts=None):
    """Ideal J per weight: BitROM scaled by operand width, then by L*V^2."""
    v = VOLTS[node] if volts is None else volts
    at_65nm_1v = (4 * 8) / (1.5 * 4) / BITROM_OPS_PER_J * (1.0 / 0.6) ** 2
    return at_65nm_1v * (node / 65) * v ** 2


def slab_ideal(node):
    return WEIGHTS * weight_energy(node) + kv_energy()


def slab_overhead(node):
    """Ideal estimate times the overhead seen on real GPUs (Eq. 2)."""
    return KAPPA * slab_ideal(node)


HC1_J_PER_WEIGHT = HC1_W / HC1_TOKENS_S / HC1_WEIGHTS


def slab_from_silicon(node):
    """Taalas HC1 figures scaled by gate pitch and V^2."""
    return (WEIGHTS * HC1_J_PER_WEIGHT * GATE_PITCH_NM[node] / GATE_PITCH_NM[6]
            * (VOLTS[node] / VOLTS[6]) ** 2)


def breakeven_batch(slab_j):
    """GPU batch above which the GPU uses less energy; None if there is none."""
    if slab_j <= GPU_J_FULL:
        return None
    return (GPU_J_BATCH1 - GPU_J_FULL) / (slab_j - GPU_J_FULL)


def rom_mm2(bits, node):
    return bits / ROM_BITS_MM2[node]


def district(node):
    """Area, printing energy, power and speed of one 70B district."""
    rom_cm2 = rom_mm2(WEIGHTS * SLAB_WEIGHT_BITS, node) / 100
    area = rom_cm2 * AREA_FACTOR
    wafers = area * 100 / WAFER_MM2
    d = {"rom_cm2": rom_cm2, "area_cm2": area, "wafers": wafers,
         "power_w": area * COOLING_W_CM2}
    d["tokens_s"] = d["power_w"] / slab_overhead(node)
    d["tokens_s_silicon"] = d["power_w"] / slab_from_silicon(node)
    if node in FAB_J_PER_WAFER:
        d["print_j"] = wafers * FAB_J_PER_WAFER[node]
    return d


def payback(node, slab_j, gpu_j, print_factor=1.0):
    """(tokens, seconds) to repay printing energy (Eq. 3)."""
    d = district(node)
    tokens = print_factor * d["print_j"] / (gpu_j - slab_j)
    return tokens, tokens * slab_j / d["power_w"]


# --- Containment ---------------------------------------------------------------
def leak_days(tokens_s, fraction=1.0):
    """Days to carry a district's weights out through its own answers."""
    return WEIGHTS * SLAB_WEIGHT_BITS / (tokens_s * BITS_PER_TOKEN * fraction) / DAY


# --- Prototype limits ----------------------------------------------------------
def rom_bits_mm2_scaled(node_nm):
    return ROM_BITS_MM2[65] * (65 / node_nm) ** 2


# --- One site ------------------------------------------------------------------
def twh_to_gw(twh):
    return twh / 8.76
