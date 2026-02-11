import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys

# Add the project root to the path so we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.analysis.data_loader import DataLoader

def parse_date(date_str):
    """Parses 'month day' string to a datetime object for sorting."""
    # Add a dummy year to make it parseable
    return pd.to_datetime(f"{date_str} 2023", format="%B %d %Y")

def plot_temporal_trends():
    print("Loading Data...")
    loader = DataLoader("resources/images")
    df = loader.load_data()
    
    if df.empty:
        print("No data loaded.")
        return

    # Output directory
    output_dir = "resources/analysis"
    os.makedirs(output_dir, exist_ok=True)

    # Pre-processing
    # Translate columns if necessary (legacy compat), but we assume English 'Treatment' from latest run
    # Ensure correct order of treatments
    treatment_order = ['Wet', 'Good Moisture', 'Dry']
    
    # Mapping logic based on 'Humidity' column from DataLoader
    def map_humidity(val):
        val = str(val).lower()
        if 'high' in val: return 'Wet'
        if 'medium' in val: return 'Good Moisture'
        if 'low' in val: return 'Dry'
        return 'Unknown'

    if 'Humidity' in df.columns:
        df['Treatment'] = df['Humidity'].apply(map_humidity)
    else:
        print("Error: 'Humidity' column not found in data.")
        print("Available columns:", df.columns.tolist())
        return

    # Filter out Unknowns
    df = df[df['Treatment'].isin(treatment_order)]
    
    # Sort DataFrame by Date
    df['DateObj'] = df['Date'].apply(parse_date)
    df = df.sort_values('DateObj')
    
    # Set Style
    sns.set_style("whitegrid")
    # Custom palette matching spectral_statistics.py
    palette = {"Wet": "#1f77b4", "Good Moisture": "#2ca02c", "Dry": "#d62728"} # Blue, Green, Red

    # --- Plot 1: Soil NIR Evolution ---
    print("Generating Soil NIR Trend Plot...")
    soil_df = df[df['Component'] == 'Soil'].copy()
    metric = 'nir_mean_reflectance'
    soil_df[metric] = pd.to_numeric(soil_df[metric], errors='coerce')
    soil_df = soil_df.dropna(subset=[metric])

    plt.figure(figsize=(10, 6))
    sns.pointplot(x='Date', y=metric, hue='Treatment', data=soil_df, 
                  hue_order=treatment_order, palette=palette, 
                  markers=['o', 's', '^'], linestyles=['-', '--', '-.'],
                  capsize=0.1, errorbar='sd') # errorbar='sd' for Standard Deviation
    
    plt.title('Temporal Evolution of Soil NIR Reflectance (Indicator of Dryness)', fontsize=14)
    plt.ylabel('NIR Mean Reflectance', fontsize=12)
    plt.xlabel('Date (Chronological)', fontsize=12)
    plt.legend(title='Treatment')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "temporal_trend_soil_nir.png"), dpi=300)
    plt.close()

    # --- Plot 2: Vegetation NDVI Evolution ---
    print("Generating Vegetation NDVI Trend Plot...")
    veg_df = df[df['Component'] == 'Vegetation'].copy()
    metric = 'ndvi'
    veg_df[metric] = pd.to_numeric(veg_df[metric], errors='coerce')
    veg_df = veg_df.dropna(subset=[metric])

    plt.figure(figsize=(10, 6))
    sns.pointplot(x='Date', y=metric, hue='Treatment', data=veg_df, 
                  hue_order=treatment_order, palette=palette, 
                  markers=['o', 's', '^'], linestyles=['-', '--', '-.'],
                  capsize=0.1, errorbar='sd')
    
    plt.title('Temporal Evolution of Vegetation NDVI (Indicator of Vigor)', fontsize=14)
    plt.ylabel('NDVI', fontsize=12)
    plt.xlabel('Date (Chronological)', fontsize=12)
    plt.legend(title='Treatment')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "temporal_trend_veg_ndvi.png"), dpi=300)
    plt.close()
    
    print(f"Plots saved to {output_dir}")

    # --- Plot 3: Vegetation NIR Evolution ---
    print("Generating Vegetation NIR Trend Plot...")
    # Reuse veg_df from previous step
    metric = 'nir_mean_reflectance'
    # Ensure column is numeric (it might be object if it had mixed types initially)
    veg_df[metric] = pd.to_numeric(veg_df[metric], errors='coerce')
    veg_df_nir = veg_df.dropna(subset=[metric])

    plt.figure(figsize=(10, 6))
    sns.pointplot(x='Date', y=metric, hue='Treatment', data=veg_df_nir, 
                  hue_order=treatment_order, palette=palette, 
                  markers=['o', 's', '^'], linestyles=['-', '--', '-.'],
                  capsize=0.1, errorbar='sd')
    
    plt.title('Temporal Evolution of Vegetation NIR Reflectance', fontsize=14)
    plt.ylabel('NIR Mean Reflectance', fontsize=12)
    plt.xlabel('Date (Chronological)', fontsize=12)
    plt.legend(title='Treatment')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "temporal_trend_veg_nir.png"), dpi=300)
    plt.close()
    
    print(f"Vegetation NIR Plot saved.")

if __name__ == "__main__":
    plot_temporal_trends()
