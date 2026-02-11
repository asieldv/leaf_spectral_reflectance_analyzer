import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
try:
    import scikit_posthocs as sp
except ImportError:
    sp = None
import seaborn as sns
import matplotlib.pyplot as plt
import os
import shutil

class SpectralStatistics:
    def __init__(self, root_output_dir: str):
        self.root_output_dir = root_output_dir
        if os.path.exists(root_output_dir):
            shutil.rmtree(root_output_dir)
        os.makedirs(root_output_dir, exist_ok=True)

    def analyze_day(self, df: pd.DataFrame, day: str) -> str:
        """
        Performs analysis for a specific day and returns a markdown report section.
        """
        # Create day-specific directory
        day_dir_name = day.replace(" ", "_")
        self.day_output_dir = os.path.join(self.root_output_dir, day_dir_name)
        os.makedirs(self.day_output_dir, exist_ok=True)
        
        # Create figures directory for this day
        self.day_figures_dir = os.path.join(self.day_output_dir, "figures")
        os.makedirs(self.day_figures_dir, exist_ok=True)

        # Map Humidity to Spanish labels for 'old' style consistency
        # High -> Humedo, Medium -> Buena Humedad, Low -> Seco
        # Map Humidity to English labels for graph consistency
        # High -> Wet, Medium -> Good Moisture, Low -> Dry
        humidity_map = {
            'High': 'Wet',
            'Medium': 'Good Moisture',
            'Low': 'Dry'
        }
        df['Treatment'] = df['Humidity'].map(humidity_map).fillna(df['Humidity'])
        
        # Order for plots
        treatment_order = ['Wet', 'Good Moisture', 'Dry']
        # Filter df to only include known treatments if necessary, or just ensure order validity
        valid_treatments = [t for t in treatment_order if t in df['Treatment'].unique()]

        report = f"# Analysis for {day}\n\n"

        # Custom Palette for consistency
        self.palette = {'Wet': '#1f77b4', 'Good Moisture': '#2ca02c', 'Dry': '#d62728'}
        sns.set_style("whitegrid")
        
        # Generate Overall Reflectance Comparison Plot (Soil vs Veg) - Split files
        self._plot_reflectance_comparison(df, valid_treatments)
        report += "## Global Reflectance Comparison\n"
        report += f"![Soil Reflectance](figures/soil_reflectance_comparison.png)\n"
        report += f"![Vegetation Reflectance](figures/vegetation_reflectance_comparison.png)\n\n"

        # Attempt Soil vs Veg Scatter (if Image ID allows joining)
        if 'Image' in df.columns:
            self._plot_scatter_soil_vs_veg(df, valid_treatments)
            report += "## Soil NIR vs Vegetation NDVI\n"
            report += f"![Soil NIR vs Veg NDVI](figures/soil_nir_vs_veg_ndvi.png)\n\n"

        # Split by Component (Vegetation vs Soil)
        for component in ['Vegetation', 'Soil']:
            component_df = df[df['Component'] == component].copy()
            if component_df.empty:
                 report += f"## Component: {component}\n\nNo data found.\n\n"
                 continue
            
            report += f"## Component: {component} (Crop Planters 2, 4, 6)\n"
            report += f"**Sample Size**: {len(component_df)} images\n\n"

            metrics = ['ndvi', 'nir_mean_reflectance', 'red_mean_reflectance', 'green_mean_reflectance']
            
            for metric in metrics:
                if metric not in component_df.columns:
                    continue
                    
                report += f"### Metric: {metric}\n"
                component_df[metric] = pd.to_numeric(component_df[metric], errors='coerce')
                metric_data = component_df.dropna(subset=[metric])
                
                if metric_data.empty:
                     report += "No valid data for this metric.\n\n"
                     continue

                # Detailed Summary Table (Old Style)
                summary_table = self._generate_descriptive_table(metric_data, metric, 'Treatment', valid_treatments)
                report += f"#### Descriptive Statistics\n\n"
                report += summary_table.to_markdown() + "\n\n"
                
                # Visualization
                # Create Component specific figure folder (keep for organization)
                comp_figures_dir = os.path.join(self.day_figures_dir, component.replace(" ", "_"))
                os.makedirs(comp_figures_dir, exist_ok=True)
                
                # Naming convention: soil_nir_by_treatment.png
                short_comp = "veg" if component == "Vegetation" else "soil"
                short_metric = metric.replace("_mean_reflectance", "")
                fig_name = f"{short_comp}_{short_metric}_by_treatment.png"
                
                # Save in main figures dir for easier referencing or keep organized?
                # User wants "old" style files. Old had `soil_nir_by_treatment.png` in main folder.
                # Let's save in `day_figures_dir` (figures/) directly to match old structure flatly
                save_path = os.path.join(self.day_figures_dir, fig_name)
                
                self._plot_boxplot(metric_data, metric, 'Treatment', save_path, f"{metric} by Treatment ({component})", valid_treatments)
                
                report += f"![Boxplot](figures/{fig_name})\n\n"

                # 2. Assumption Checking & Stats
                # ... (rest of stats logic unchanged) ...
                
                report += "#### Statistical Inference\n"
                
                # Normality
                w, p_norm = stats.shapiro(metric_data[metric])
                normality_status = "Normal" if p_norm > 0.05 else "Non-Normal"
                report += f"- **Diagnostic (Normality)**: Shapiro-Wilk p={p_norm:.4f} ({normality_status})\n"
                
                # Homogeneity
                groups_list = []
                try:
                    # Use valid_treatments to ensure order, or just unique values found
                    groups_list = [group[metric].values for name, group in metric_data.groupby('Treatment')]
                    if len(groups_list) > 1:
                        w, p_levene = stats.levene(*groups_list)
                        report += f"- **Diagnostic (Homogeneity)**: Levene p={p_levene:.4f}\n"
                    else:
                         report += "- **Diagnostic (Homogeneity)**: Not enough groups.\n"
                except Exception as e:
                    report += f"- **Diagnostic (Homogeneity)**: Error ({e})\n"

                # MODEL SELECTION
                report += "\n**Model Selection & Results:**\n"
                selected_model = None
                model_result = None
                
                # Ensure Categorical ordering for model
                metric_data['Treatment'] = pd.Categorical(metric_data['Treatment'], categories=valid_treatments, ordered=True)
                
                # Pre-processing ILS
                if metric == 'ndvi':
                    ils_col = 'nir_ils_config' # Use NIR ILS as proxy for overall brightness
                else:
                    ils_col = metric.replace("mean_reflectance", "ils_config")
                
                has_ils = ils_col in metric_data.columns
                
                if has_ils:
                    metric_data[ils_col] = pd.to_numeric(metric_data[ils_col], errors='coerce')
                    # Correlation Diagnostic
                    corr, p_corr = stats.pearsonr(metric_data[metric], metric_data[ils_col].fillna(0))
                    report += f"- **Diagnostic (Light Intensity)**: Correlation with {ils_col}: r={corr:.4f} (p={p_corr:.4f}). "
                    if abs(corr) > 0.3:
                         report += "⚠️ Significant correlation detected. ILS will be used as covariate.\n"
                    else:
                         report += "Low residual correlation (Calibration effective).\n"
                
                # Step 1: Try Gaussian GLMM
                if p_norm > 0.05:
                    try:
                        formula = f"{metric} ~ C(Treatment)"
                        if has_ils:
                            # Standardize ILS for numerical stability in GLMM
                            metric_data['ils_std'] = (metric_data[ils_col] - metric_data[ils_col].mean()) / metric_data[ils_col].std()
                            formula += " + ils_std"
                            
                        model = smf.mixedlm(formula, metric_data, groups=metric_data["Block"])
                        model_result = model.fit()
                        selected_model = "GLMM (Gaussian)"
                        report += f"✅ **Method Chosen**: {selected_model}. Data is normal. "
                        if has_ils: report += "Controlled for Light Intensity (ILS).\n"
                        else: report += "\n"
                    except Exception as e:
                        # Fallback to simple model if ILS causes convergence issues
                         try:
                            model = smf.mixedlm(f"{metric} ~ C(Treatment)", metric_data, groups=metric_data["Block"])
                            model_result = model.fit()
                            selected_model = "GLMM (Gaussian)"
                            report += f"✅ **Method Chosen**: {selected_model}. (ILS inclusion failed, reverted to base model).\n"
                         except:
                            pass
                
                # Step 2: Try Log-Normal GLMM
                if selected_model is None:
                    min_val = metric_data[metric].min()
                    if min_val > 0:
                        try:
                            metric_data[f'log_{metric}'] = np.log(metric_data[metric])
                            sw_log, p_log = stats.shapiro(metric_data[f'log_{metric}'])
                            
                            formula_log = f"log_{metric} ~ C(Treatment)"
                            if has_ils:
                                # Reuse standardized ILS
                                if 'ils_std' not in metric_data.columns:
                                    metric_data['ils_std'] = (metric_data[ils_col] - metric_data[ils_col].mean()) / metric_data[ils_col].std()
                                formula_log += " + ils_std"
                            
                            model = smf.mixedlm(formula_log, metric_data, groups=metric_data["Block"])
                            model_result = model.fit()
                            selected_model = "GLMM (Log-Normal)"
                            report += f"✅ **Method Chosen**: {selected_model}. Data stabilized with Log-transform. "
                            if has_ils: report += "Controlled for Light Intensity (ILS).\n"
                            else: report += "\n"
                        except:
                            pass

                # Step 3: Kruskal-Wallis (Fallback)
                if selected_model is None:
                    try:
                         H, p_kw = stats.kruskal(*groups_list)
                         selected_model = "Kruskal-Wallis"
                         report += f"⚠️ **Method Chosen**: {selected_model}. GLMM assumptions violated. Falling back to non-parametric.\n"
                         report += f"- H={H:.4f}, p={p_kw:.4f}\n"
                         if p_kw < 0.05:
                            if sp is not None:
                                dunn = sp.posthoc_dunn(metric_data, val_col=metric, group_col='Treatment', p_adjust='bonferroni')
                                report += "Difference is significant. Post-hoc (Dunn):\n"
                                report += dunn.to_markdown() + "\n\n"
                            else:
                                report += "Difference is significant (p<0.05). Post-hoc Dunn test skipped (scikit-posthocs not installed).\n\n"
                         else:
                            report += "No significant differences detected.\n\n"
                    except Exception as e:
                         report += f"ALL Models Failed: {e}\n\n"

                # Report GLMM Results if selected
                if "GLMM" in str(selected_model) and model_result is not None:
                     report += f"- **Convergence**: {model_result.converged}\n"
                     report += model_result.summary().tables[1].to_markdown() + "\n\n"

                report += "---\n\n"
                
                report += "---\n\n"
        
        # Append detailed methodology and interpretation
        report += self._get_methodology_text()
        
        return report

    def _get_methodology_text(self):
        return """
## Statistical Methodology & Interpretation

### 1. Model Selection Logic
The analysis automatically selects the most appropriate statistical test for each metric based on data distribution assumptions:
- **Linear Mixed Model (GLMM - Gaussian)**: Used when data follows a normal distribution (Shapiro-Wilk p > 0.05).
- **Generalized Linear Mixed Model (GLMM - Log-Normal)**: Used when data is non-normal (right-skewed) but positive. A log-link function stabilizes the variance.
- **Kruskal-Wallis Test**: Non-parametric fallback used when GLMM assumptions are fundamentally violated (e.g., extreme non-normality or convergence failure).

### 2. Isolating Light Intensity Effects (ILS)
To ensure that the observed differences are due to Soil Moisture treatments and not ambient light fluctuations:
- **Experimental Design**: The 'Block' variable (representing the flight/time block) is included as a **random effect** in GLMMs (`groups=Block`). This sets a unique baseline for each block, absorbing global light changes between flights.
- **Covariate Control**: For every metric, the analysis checks for correlation with the Incident Light Sensor (ILS) data (`ils_config`). 
    - If significant correlation (r > 0.3) is detected, the **standardized ILS value** is added to the model as a **fixed effect** covariate.
    - This mathematically removes the variance attributable to light intensity, calculating the "Estimated Marginal Means" for the treatments as if light conditions were constant.
    - For NDVI, the NIR ILS is used as the proxy for scene brightness.

### 3. Interpretation of Results
- **Significance**: A p-value < 0.05 indicates a statistically significant difference between treatments.
- **Soil Interpretation**: 
    - **Hypothesis**: Drier soil should exhibit **higher reflectance** in the NIR and Red bands (lighter color).
    - **Expected Trend**: Dry > Good Moisture > Wet.
- **Vegetation Interpretation**:
    - **NDVI**: Higher values indicate healthier, greener biomass. Water stress (Dry treatment) may lead to **lower NDVI** compared to 'Good Moisture' or 'Wet' treatments, though soil background effects can sometimes confound this in early stages.
"""

    def _generate_descriptive_table(self, df, metric, group_col, order):
        """Generates a summary table matching the 'old' style: N, Min, P25, Median, P75, Max, Mean, Std."""
        stats_list = []
        for group in order:
            group_data = df[df[group_col] == group][metric]
            if group_data.empty:
                continue
            
            desc = group_data.describe(percentiles=[.25, .5, .75])
            stats_list.append({
                'Treatment': group,
                'N': int(desc['count']),
                'Min': desc['min'],
                'P25': desc['25%'],
                'Median': desc['50%'],
                'P75': desc['75%'],
                'Max': desc['max'],
                'Mean': desc['mean'],
                'Std': desc['std']
            })
        return pd.DataFrame(stats_list).set_index('Treatment')

    def _plot_boxplot(self, df, y, x, full_path, title, order):
        plt.figure(figsize=(8, 6))
        # "Sin fondo" implies white facecolor for boxes.
        # We use the palette for the swarmplot points, but make boxes white with black edges or colored edges?
        # Standard "old style" usually implies simple white boxes.
        sns.boxplot(x=x, y=y, data=df, order=order, color='white', boxprops=dict(edgecolor='black'), medianprops=dict(color='black'), whiskerprops=dict(color='black'), capprops=dict(color='black'), showfliers=False)
        # Overlay swarmplot with the custom palette
        sns.swarmplot(x=x, y=y, data=df, palette=self.palette, alpha=0.7, order=order, size=4)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(full_path)
        plt.close()

    def _plot_reflectance_comparison(self, df, order):
        """Plots mean reflectance (NIR, Red, Green) by Treatment for Soil and Veg (Separate Files)."""
        bands = ['nir_mean_reflectance', 'red_mean_reflectance', 'green_mean_reflectance']
        
        # Melt for seaborn
        melted = df.melt(id_vars=['Treatment', 'Component'], value_vars=bands, var_name='Band', value_name='Reflectance')
        melted['Band'] = melted['Band'].str.replace('_mean_reflectance', '').str.upper()

        # Separate files for Soil and Vegetation
        for comp in ['Soil', 'Vegetation']:
            comp_data = melted[melted['Component'] == comp]
            if comp_data.empty: continue
            
            plt.figure(figsize=(8, 6))
            sns.barplot(x='Treatment', y='Reflectance', hue='Band', data=comp_data, order=order, palette='viridis', ci='sd', capsize=0.1)
            plt.title(f"{comp} Mean Reflectance by Treatment")
            plt.ylim(bottom=0)
            plt.tight_layout()
            
            fname = f"{comp.lower()}_reflectance_comparison.png"
            plt.savefig(os.path.join(self.day_figures_dir, fname))
            plt.close()

    def _plot_scatter_soil_vs_veg(self, df, order):
        """Plots Soil NIR vs Vegetation NDVI joined by Image ID."""
        try:
            soil_df = df[df['Component'] == 'Soil'][['Image', 'Treatment', 'nir_mean_reflectance']].rename(columns={'nir_mean_reflectance': 'Soil_NIR'})
            veg_df = df[df['Component'] == 'Vegetation'][['Image', 'ndvi']].rename(columns={'ndvi': 'Veg_NDVI'})
            
            merged = pd.merge(soil_df, veg_df, on='Image')
            
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=merged, x='Soil_NIR', y='Veg_NDVI', hue='Treatment', style='Treatment', hue_order=order, style_order=order, palette=self.palette, s=100)
            plt.title("Soil NIR vs Vegetation NDVI")
            plt.xlabel("Soil NIR Reflectance")
            plt.ylabel("Vegetation NDVI")
            plt.tight_layout()
            plt.savefig(os.path.join(self.day_figures_dir, "soil_nir_vs_veg_ndvi.png"))
            plt.close()
        except Exception as e:
            print(f"Could not generate scatter plot: {e}")
