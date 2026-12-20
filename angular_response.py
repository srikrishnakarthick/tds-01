import numpy as np

# Digitized from Fig. 1B (Bhavana et al., 2022) — FOV Hartley-Huggins Channel
# Applied to both HH and Hu channels (same wedge mounting geometry; paper only plots HH)
BHAVANA_ALPHA_DEG = np.array([
    -90, -80, -70, -60, -50, -40, -30, -20, -10,
      0,  10,  20,  30,  40,  50,  60,  70,  80,  90
], dtype=float)

BHAVANA_G_FORE = np.array([
    0.52, 0.72, 0.89, 0.96, 1.00, 0.98, 0.94, 0.85, 0.69,
    0.50, 0.30, 0.12, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00
], dtype=float)

BHAVANA_G_AFT = np.array([
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.28,
    0.47, 0.66, 0.84, 0.93, 0.98, 1.00, 0.98, 0.91, 0.76, 0.55
], dtype=float)


def eval_g_alpha(alpha_deg, mode="total"):
    """
    Evaluate normalized angular response g(alpha) from Bhavana et al. (2022) Fig. 1B.
    mode:
      - 'fore'  : Fore face only (peaks at -50 deg)
      - 'aft'   : Aft face only (peaks at +50 deg)
      - 'auto'  : Fore for alpha <= 0 deg, Aft for alpha > 0 deg
      - 'total' : Fore + Aft combined (~0.93–1.00 across -70 to +70 deg)
    """
    a = np.asarray(alpha_deg, dtype=float)
    g_fore = np.interp(a, BHAVANA_ALPHA_DEG, BHAVANA_G_FORE, left=0.0, right=0.0)
    g_aft  = np.interp(a, BHAVANA_ALPHA_DEG, BHAVANA_G_AFT,  left=0.0, right=0.0)
    if mode == "fore":
        return g_fore
    if mode == "aft":
        return g_aft
    if mode == "auto":
        return np.where(a <= 0.0, g_fore, g_aft)
    return g_fore + g_aft


if __name__ == "__main__":
    test = np.array([-50, -20, 0, 20, 50])
    print("alpha:", test)
    print("fore :", np.round(eval_g_alpha(test, "fore"), 3))
    print("aft  :", np.round(eval_g_alpha(test, "aft"), 3))
    print("total:", np.round(eval_g_alpha(test, "total"), 3))
