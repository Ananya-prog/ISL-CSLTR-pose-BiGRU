"""
Step 7 (Reviewer issue 6): score the live unseen-signer test.

Protocol: for each unseen signer, type the Signer ID and the Target sentence
into the app, sign the sentence, then change the target for the next one.

    python live_eval.py results/live_log_*.csv

A trial = one (signer, target) block. It counts as correct when the most
frequent STABLE prediction in that block equals the target sentence.
Also reports latency and FPS measured during the session.
"""

import sys
import glob
import pandas as pd


def main(paths):

    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df["target_sentence"].notna() & (df["target_sentence"].astype(str).str.len() > 0)]

    norm = lambda s: str(s).strip().lower()
    trials = []

    # Keypoint app: each recorded SPACE-to-SPACE segment is one trial
    if "mode" in df.columns and (df["mode"] == "segment").any():
        seg = df[df["mode"] == "segment"]
        t = pd.DataFrame({"signer": seg["signer"], "target": seg["target_sentence"],
                          "predicted": seg["raw_prediction"],
                          "correct": [norm(a) == norm(b) for a, b in
                                      zip(seg["raw_prediction"], seg["target_sentence"])],
                          "mean_confidence": seg["raw_confidence"]})
        report(t, seg)
        return

    for (signer, target), g in df.groupby(["signer", "target_sentence"]):

        stable = g["stable_prediction"].dropna()
        stable = stable[stable.astype(str).str.len() > 0]
        top = stable.mode().iloc[0] if len(stable) else ""

        trials.append({"signer": signer, "target": target, "predicted": top,
                       "correct": norm(top) == norm(target),
                       "mean_confidence": g["raw_confidence"].mean()})

    report(pd.DataFrame(trials), df)


def report(t, df):

    t.to_csv("results/live_eval_trials.csv", index=False)

    print(t.to_string(index=False))
    print("\nSigners:", t["signer"].nunique(), "  sentences:", t["target"].nunique(),
          "  trials:", len(t))
    print(f"Trial accuracy: {100 * t['correct'].mean():.1f}%")
    print("Per signer:\n", (100 * t.groupby("signer")["correct"].mean()).round(1).to_string())
    print(f"Inference latency per clip: median {df['latency_ms'].median():.1f} ms, "
          f"p95 {df['latency_ms'].quantile(0.95):.1f} ms")
    if "keypoint_ms" in df.columns:
        print(f"MediaPipe time per frame: median {df['keypoint_ms'].median():.1f} ms")
    print(f"Measured camera FPS: median {df['fps'].median():.1f}")


if __name__ == "__main__":
    paths = [p for a in sys.argv[1:] for p in glob.glob(a)]
    main(paths)
