import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from tkinter import *
from tkinter import messagebox



# LOAD DATASET ONLY


try:
    df = pd.read_csv("crop_data.csv")

    print("Dataset loaded successfully")
    print(f" Total Rows   : {df.shape[0]}")
    print(f" Total Columns: {df.shape[1]}")
    print(df.head())

except FileNotFoundError:
    messagebox.showerror(
        "Dataset Error",
        "crop_data.csv file not found.\nPlease keep it in the same folder."
    )
    exit()

 
 # DATA PREPROCESSING
 

# --- Convert Area: hectare → acre (1 ha = 2.47 acres) ---
df["Area"] = df["Area"] * 2.47

# --- Handle Missing Values (Mean Imputation) ---
before_missing = df.isnull().sum().sum()
df.fillna(df.mean(numeric_only=True), inplace=True)
print(f"  Missing values filled: {before_missing} cells imputed")

# --- Outlier Removal using IQR ---
before_rows = len(df)
Q1  = df['Yield'].quantile(0.25)
Q3  = df['Yield'].quantile(0.75)
IQR = Q3 - Q1
df  = df[(df['Yield'] >= Q1 - 1.5 * IQR) & (df['Yield'] <= Q3 + 1.5 * IQR)]
print(f"  Outliers removed: {before_rows - len(df)} rows dropped")

# Adjust dataset for compatibility
if 'Area' in df.columns:
    df.rename(columns={
        'Item': 'Crop',
        'average_rain_fall_mm_per_year': 'Rainfall',
        'avg_temp': 'Temperature',
        'pesticides_tonnes': 'Fertilizer',
        'hg/ha_yield': 'Yield'
    }, inplace=True)

    # Convert Yield from hg/ha to tons/acre (1 hg/ha = 0.000404686 tons/acre)
    df['Yield'] = df['Yield'] * 0.000404686

    # Ensure Area is numeric
    df['Area'] = pd.to_numeric(df['Area'], errors='coerce')

    print("Dataset adjusted for compatibility.")

 
#    FEATURE SELECTION & MODEL TRAINING
 

# Rename X to features to avoid conflict with tkinter's X constant
features = df[['Rainfall', 'Temperature', 'Fertilizer', 'Area']]
labels = df['Yield']

X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# --- Evaluation Metrics ---
r2   = r2_score(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n Model Evaluation")
print(f"   R² Score : {r2*100:.1f}%")
print(f"   MAE      : {mae:.3f} tons/acre")
print(f"   RMSE     : {rmse:.3f} tons/acre")

 
#    VISUALIZATION FUNCTION
 
def show_graphs():
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(
        "🌾 Paddy Crop Yield – Exploratory Data Analysis",
        fontsize=15, fontweight='bold', y=1.01
    )
    fig.patch.set_facecolor("#f0f4f0")

    # --- 1. Histogram: Yield Distribution ---
    ax1 = axes[0, 0]
    sns.histplot(df['Yield'], kde=True, color="#2e7d32", ax=ax1)
    ax1.set_title("Yield Distribution", fontweight='bold')
    ax1.set_xlabel("Yield (tons/acre)")
    ax1.set_ylabel("Frequency")

    # --- 2. Scatter: Rainfall vs Yield ---
    ax2 = axes[0, 1]
    sns.scatterplot(
        x=df['Rainfall'], y=df['Yield'],
        hue=df['Yield'], palette="YlGn",
        ax=ax2, legend=False, alpha=0.7
    )
    ax2.set_title("Rainfall vs Yield", fontweight='bold')
    ax2.set_xlabel("Rainfall (mm/year)")
    ax2.set_ylabel("Yield (tons/acre)")

    # --- 3. Boxplot: Temperature by Crop ---
    ax3 = axes[0, 2]
    if 'Crop' in df.columns:
        sns.boxplot(x=df['Crop'], y=df['Temperature'],
                    palette="Set2", ax=ax3)
        ax3.set_title("Temperature Distribution by Crop", fontweight='bold')
        ax3.set_xlabel("Crop Type")
        ax3.tick_params(axis='x', rotation=20)
    else:
        sns.boxplot(y=df['Temperature'], color="orange", ax=ax3)
        ax3.set_title("Temperature Boxplot", fontweight='bold')
    ax3.set_ylabel("Temperature (°C)")

    # --- 4. Bar Chart: Average Yield by Crop (IMPROVED) ---
    ax4 = axes[1, 0]
    if 'Crop' in df.columns:
        crop_avg = df.groupby('Crop')['Yield'].mean().sort_values()
        bars = ax4.barh(crop_avg.index, crop_avg.values,
                        color=sns.color_palette("Greens_d", len(crop_avg)))
        ax4.set_title("Average Yield by Crop Type", fontweight='bold')
        ax4.set_xlabel("Avg Yield (tons/acre)")
        # Add value labels
        for bar in bars:
            ax4.text(
                bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f}", va='center', fontsize=9
            )
    else:
        sns.barplot(x=df.index[:30], y=df['Yield'][:30],
                    color="purple", ax=ax4)
        ax4.set_title("Yield Comparison", fontweight='bold')

    # --- 5. Actual vs Predicted (ADDED) ---
    ax5 = axes[1, 1]
    ax5.scatter(y_test, y_pred, color="#1565c0", alpha=0.6, edgecolors='white', s=60)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax5.plot(lims, lims, 'r--', linewidth=2, label="Perfect Prediction")
    ax5.set_title("Actual vs Predicted Yield", fontweight='bold')
    ax5.set_xlabel("Actual Yield (tons/acre)")
    ax5.set_ylabel("Predicted Yield (tons/acre)")
    ax5.legend(fontsize=8)
    ax5.text(
        0.05, 0.92, f"R² = {r2*100:.1f}%",
        transform=ax5.transAxes,
        fontsize=10, color='darkred', fontweight='bold'
    )

    # --- 6. Correlation Heatmap ---
    ax6 = axes[1, 2]
    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True, fmt=".2f",
        cmap="coolwarm", linewidths=0.5,
        ax=ax6
    )
    ax6.set_title("Correlation Heatmap", fontweight='bold')

    plt.tight_layout()
    plt.show()

 
#    PREDICTION FUNCTION
 

def predict_yield():
    try:
        rainfall = float(entry_rainfall.get())
        temp     = float(entry_temp.get())
        fert     = float(entry_fert.get())
        area     = float(entry_area.get())   # user enters acres

        # Validate ranges
        if not (400 <= rainfall <= 1600):
            messagebox.showwarning("Warning", "Rainfall should be between 400–1600 mm/year")
            return
        if not (18 <= temp <= 42):
            messagebox.showwarning("Warning", "Temperature should be between 18–42 °C")
            return
        if not (40 <= fert <= 250):
            messagebox.showwarning("Warning", "Fertilizer should be between 40–250 kg/acre")
            return

        data   = np.array([[rainfall, temp, fert, area]])
        result = model.predict(data)[0]

        messagebox.showinfo(
            "🌾 Prediction Result",
            f"Predicted Paddy Yield:\n\n"
            f"  {result:.2f} tons/acre\n"
            f"  {result * area:.2f} tons total for {area:.1f} acres\n\n"
            f"Model Accuracy (R²): {r2*100:.1f}%\n"
            f"Avg Error (MAE): ±{mae:.3f} tons/acre"
        )

    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numeric values in all fields.")

 
#    GUI
 

root = Tk()
root.title(" Paddy Crop Yield Prediction System")
root.geometry("500x600")
root.config(bg="#e8f5e9")
root.resizable(False, False)

# ---- Header ----
header = Frame(root, bg="#1b5e20", pady=12)
header.pack(fill=X)
Label(
    header,
    text="Paddy Crop Yield Prediction",
    font=("Georgia", 17, "bold"),
    bg="#1b5e20", fg="white"
).pack()
Label(
    header,
    text="Designed for Tamil Nadu Farmers",
    font=("Georgia", 9, "italic"),
    bg="#1b5e20", fg="#a5d6a7"
).pack()

# ---- Input Frame ----
form = Frame(root, bg="#e8f5e9", pady=10)
form.pack(fill=X, padx=30)

def make_field(parent, label_text, hint_text):
    Label(parent, text=label_text, bg="#e8f5e9",
          font=("Arial", 10, "bold"), anchor="w").pack(fill=X, pady=(10, 0))
    entry = Entry(parent, width=40, font=("Arial", 11),
                  relief=FLAT, bd=2, highlightthickness=1,
                  highlightbackground="#81c784", highlightcolor="#2e7d32")
    entry.pack(pady=2, ipady=4)
    Label(parent, text=hint_text, bg="#e8f5e9",
          font=("Arial", 8), fg="#757575", anchor="w").pack(fill=X)
    return entry

entry_rainfall = make_field(form, "Rainfall (mm/year)", "Typical range: 400 – 1600 mm")
entry_temp     = make_field(form, "Temperature (°C)",   "Typical range: 18 – 42 °C")
entry_fert     = make_field(form, "Fertilizer (kg/acre)","Typical range: 40 – 250 kg/acre")
entry_area     = make_field(form, "Farm Area (Acres)",   "1 acre = 4046.86 m²")

# ---- Buttons ----
btn_frame = Frame(root, bg="#e8f5e9", pady=15)
btn_frame.pack()

Button(
    btn_frame,
    text="Predict Yield",
    command=predict_yield,
    bg="#2e7d32", fg="white",
    font=("Arial", 11, "bold"),
    width=18, relief=FLAT, cursor="hand2", pady=6
).grid(row=0, column=0, padx=10)

Button(
    btn_frame,
    text="  Show Graphs",
    command=show_graphs,
    bg="#1565c0", fg="white",
    font=("Arial", 11, "bold"),
    width=18, relief=FLAT, cursor="hand2", pady=6
).grid(row=0, column=1, padx=10)

# ---- Metrics Panel ----
metrics = Frame(root, bg="#c8e6c9", bd=1, relief=GROOVE, padx=10, pady=10)
metrics.pack(fill=X, padx=30, pady=5)

Label(metrics, text="Model Performance",
      font=("Arial", 10, "bold"), bg="#c8e6c9", fg="#1b5e20").pack()

metrics_text = (
    f"R² Score: {r2*100:.1f}%     |     "
    f"MAE: {mae:.3f} tons/acre     |     "
    f"RMSE: {rmse:.3f} tons/acre"
)
Label(metrics, text=metrics_text,
      font=("Arial", 9), bg="#c8e6c9", fg="#2e7d32").pack(pady=4)

Label(
    metrics,
    text=f"Trained on {len(X_train)} samples  •  Tested on {len(X_test)} samples",
    font=("Arial", 8), bg="#c8e6c9", fg="#555"
).pack()

# ---- Footer ----
Label(
    root,
    text="CAF6203 – Python Programming | Assignment II",
    font=("Arial", 8), bg="#e8f5e9", fg="#9e9e9e"
).pack(side=BOTTOM, pady=8)

root.mainloop()