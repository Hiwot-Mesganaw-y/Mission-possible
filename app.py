"""
app.py - Interactive Customs Under-Invoicing Inspector (Gradio UI)
Run with: python app.py
"""
import gradio as gr
import joblib
import numpy as np
import pandas as pd

# Load saved model and reference prices
artifacts = joblib.load("data/fraud_detector.joblib")
model = artifacts["model"]
train_cols = artifacts["columns"]
feats = artifacts["features"]
ref = pd.read_csv(artifacts["ref_path"])

PRODUCTS = sorted(ref["product"].unique().tolist())
ORIGINS = sorted(ref["origin"].unique().tolist())


def score_single(product, origin, weight_kg, declared_price_per_kg, hist_z, hist_n, threshold):
    match = ref[(ref["product"] == product) & (ref["origin"] == origin)]
    if match.empty:
        return "⚠️ Error: Selected product and origin combination is not in reference_prices.csv.", "", ""

    median_price = float(match["median_price_per_kg"].iloc[0])
    log_sd = float(match["log_sd"].iloc[0])

    ratio = declared_price_per_kg / median_price
    log_ratio = np.log(ratio)
    z = log_ratio / log_sd
    log_weight = np.log(max(1.0, weight_kg))

    row = pd.DataFrame([{
        "product": product,
        "origin": origin,
        "z": z,
        "log_ratio": log_ratio,
        "log_weight": log_weight,
        "hist_z": hist_z,
        "hist_n": hist_n,
    }])

    X = pd.concat([row[feats], pd.get_dummies(row[["product", "origin"]])], axis=1).astype(float)
    X = X.reindex(columns=train_cols, fill_value=0.0)

    prob = float(model.predict_proba(X)[0, 1])
    normal_low = median_price * np.exp(-2 * log_sd)
    normal_high = median_price * np.exp(2 * log_sd)
    pct_diff = (1 - ratio) * 100

    decision = "🚨 FLAG FOR CUSTOMS INSPECTION" if prob >= threshold else "✅ CLEARED (Within Normal Range)"

    reasons = []
    if pct_diff > 0:
        reasons.append(f"Declared ${declared_price_per_kg:.4f}/kg is {pct_diff:.1f}% below the reference median (${median_price:.4f}/kg).")
    else:
        reasons.append(f"Declared ${declared_price_per_kg:.4f}/kg is {abs(pct_diff):.1f}% above the reference median (${median_price:.4f}/kg).")

    reasons.append(f"Normal 95% market price range for {product} ({origin}): ${normal_low:.4f} – ${normal_high:.4f}/kg (z-score: {z:.2f}).")

    if hist_n >= 5 and hist_z < -0.5:
        reasons.append(f"Importer history warning: average past z-score is {hist_z:.2f} across {int(hist_n)} earlier shipments.")

    return decision, f"{prob:.1%}", "\n".join(f"• {r}" for r in reasons)


def score_csv(file_obj, threshold):
    if file_obj is None:
        return None
    df = pd.read_csv(file_obj.name)
    merged = df.merge(ref, on=["product", "origin"], how="left")
    merged["ratio"] = merged["declared_price_per_kg"] / merged["median_price_per_kg"]
    merged["log_ratio"] = np.log(merged["ratio"])
    merged["z"] = merged["log_ratio"] / merged["log_sd"]
    merged["log_weight"] = np.log(merged["weight_kg"].clip(lower=1.0))
    if "hist_z" not in merged.columns:
        merged["hist_z"] = 0.0
    if "hist_n" not in merged.columns:
        merged["hist_n"] = 0

    X = pd.concat([merged[feats], pd.get_dummies(merged[["product", "origin"]])], axis=1).astype(float)
    X = X.reindex(columns=train_cols, fill_value=0.0)

    merged["fraud_probability"] = model.predict_proba(X)[:, 1].round(4)
    merged["flag_for_inspection"] = merged["fraud_probability"] >= threshold

    out_path = "data/scored_upload.csv"
    merged.to_csv(out_path, index=False)
    return out_path


with gr.Blocks(title="Customs Under-Invoicing Detector") as demo:
    gr.Markdown("# 🛃 Customs Under-Invoicing Detector")
    gr.Markdown("Test individual import declarations or upload a CSV batch to score shipments against Ethiopian UN Comtrade reference prices.")

    with gr.Tab("Single Shipment Inspector"):
        with gr.Row():
            with gr.Column():
                product_in = gr.Dropdown(choices=PRODUCTS, value=PRODUCTS[0], label="Product")
                origin_in = gr.Dropdown(choices=ORIGINS, value=ORIGINS[0], label="Origin")
                weight_in = gr.Number(value=25000, label="Net Weight (kg)")
                price_in = gr.Number(value=0.25, label="Declared Price per kg (USD)")
                hist_z_in = gr.Slider(minimum=-4.0, maximum=2.0, value=0.0, step=0.1, label="Importer Past Avg Z-Score (0 = neutral/new)")
                hist_n_in = gr.Slider(minimum=0, maximum=100, value=0, step=1, label="Importer Past Shipment Count")
                thresh_in = gr.Slider(minimum=0.05, maximum=0.95, value=0.50, step=0.05, label="Inspection Flag Threshold")
                btn = gr.Button("Evaluate Declaration", variant="primary")
            with gr.Column():
                decision_out = gr.Textbox(label="Decision")
                prob_out = gr.Textbox(label="Under-Invoicing Risk Score")
                reason_out = gr.Textbox(label="Explanation for Customs Officer", lines=5)

        btn.click(
            fn=score_single,
            inputs=[product_in, origin_in, weight_in, price_in, hist_z_in, hist_n_in, thresh_in],
            outputs=[decision_out, prob_out, reason_out],
        )

    with gr.Tab("Batch CSV Scoring"):
        gr.Markdown("Upload a CSV with columns: `product`, `origin`, `weight_kg`, `declared_price_per_kg` (optional: `hist_z`, `hist_n`).")
        file_in = gr.File(label="Upload Declarations CSV", file_types=[".csv"])
        batch_thresh = gr.Slider(minimum=0.05, maximum=0.95, value=0.50, step=0.05, label="Inspection Flag Threshold")
        batch_btn = gr.Button("Score Batch CSV", variant="primary")
        file_out = gr.File(label="Download Scored Results CSV")

        batch_btn.click(fn=score_csv, inputs=[file_in, batch_thresh], outputs=file_out)

if __name__ == "__main__":
    demo.launch(share=True)
