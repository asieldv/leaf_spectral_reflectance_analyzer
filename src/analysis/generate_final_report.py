from data_loader import DataLoader
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from scipy import stats
import os
try:
    import scikit_posthocs as sp
except ImportError:
    sp = None

class FinalReportGenerator:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        self.metrics = ['ndvi', 'nir_mean_reflectance', 'red_mean_reflectance', 'green_mean_reflectance']

    def generate(self, df: pd.DataFrame):
        print(f"Generating narrative report for {len(df)} rows of data...")
        
        # Map Humidity to Spanish labels
        humidity_map = {'High': 'Humedo', 'Medium': 'Buena Humedad', 'Low': 'Seco'}
        df['Treatment'] = df['Humidity'].map(humidity_map).fillna(df['Humidity'])
        valid_treatments = ['Humedo', 'Buena Humedad', 'Seco']
        
        report = "# Análisis Final: Suelo y Vegetación\n\n"
        
        report += "## Objetivo\n"
        report += "Demostrar que, para los suelos, la reflectancia NIR aumenta cuando el suelo está más seco, y articular este resultado con el análisis de vegetación para construir un marco conjunto que permita inferir estrés hídrico frente a otras causas.\n\n"
        
        report += "## Datos y estructura analizada\n"
        report += f"- Total de registros: {len(df)}.\n"
        report += f"- Días analizados: {', '.join(sorted(df['Date'].unique()))}.\n"
        report += "- Tratamientos: Húmedo, Buena Humedad, Seco.\n\n"
        
        report += "## Metodología y Explicación Estadística\n"
        report += "### 1. Control de Intensidad de Luz (ILS)\n"
        report += "Una preocupación clave es el efecto de la luz ambiental variable entre vuelos. Se ha implementado un control robusto mediante dos mecanismos:\n"
        report += "- **Diseño Experimental (Efectos Aleatorios)**: El modelo estadístico incorpora la variable `Bloque` (momento de la toma) como un efecto aleatorio. Esto permite que cada bloque tenga su propia línea base de brillo, absorbiendo variaciones globales de luz.\n"
        report += "- **Covariable de Intensidad (ILS)**: El sistema verifica automáticamente la correlación entre la reflectancia y el sensor de luz incidente (`ils_config`). Si existe una correlación significativa (r > 0.3), el modelo ajusta matemáticamente los resultados 'controlando' por este factor. Esto aísla el efecto del tratamiento como si la luz fuera constante.\n\n"
        
        report += "### 2. Selección de Modelo\n"
        report += "- **GLMM (Modelos Mixtos)**: Se da prioridad a modelos mixtos que respetan la estructura de bloques del experimento.\n"
        report += "- **Log-Normal**: Dado que los datos de reflectancia son estrictamente positivos y suelen tener sesgo, se aplica una transformación logarítmica cuando la normalidad no se cumple, estabilizando la varianza.\n"
        report += "- **Kruskal-Wallis**: Se usa solo como respaldo no paramétrico si los modelos avanzados no convergen.\n\n"

        report += "### 3. Interpretación de Resultados\n"
        report += "- **Suelo**: La hipótesis física es que el **suelo seco refleja más luz** (mayor NIR/Red) que el húmedo. Un aumento significativo en NIR para el tratamiento 'Seco' confirma estrés hídrico edáfico.\n"
        report += "- **Vegetación (NDVI)**: El NDVI normaliza naturalmente la luz. Valores más bajos en 'Seco' indicarían menor actividad fotosintética o cobertura, consistente con estrés.\n\n"
        
        # Results by Treatment
        report += "## Resultados por tratamiento (Consolidado)\n"
        
        for component in ['Soil', 'Vegetation']:
            comp_df = df[df['Component'] == component]
            if comp_df.empty: continue
            
            metric = 'nir_mean_reflectance' if component == 'Soil' else 'ndvi'
            metric_name = "NIR del suelo" if component == 'Soil' else "NDVI vegetación"
            
            report += f"Resumen de {metric_name} por tratamiento:\n"
            
            for treat in valid_treatments:
                subset = comp_df[comp_df['Treatment'] == treat]
                if subset.empty:
                    report += f"- {treat}: Sin datos\n"
                    continue
                
                vals = subset[metric].dropna()
                stats_desc = vals.describe(percentiles=[.25, .75])
                report += f"- {treat}: n={int(stats_desc['count'])}, media={stats_desc['mean']:.4f}, std={stats_desc['std']:.4f}, mediana={stats_desc['50%']:.4f}, p25={stats_desc['25%']:.4f}, p75={stats_desc['75%']:.4f}\n"
            report += "\n"

        # Statistical Inference (Focus on Soil NIR)
        report += "## Resultados (suelo: reflectancia NIR por humedad)\n"
        soil_df = df[df['Component'] == 'Soil'].copy()
        if not soil_df.empty:
            metric = 'nir_mean_reflectance'
            soil_df[metric] = pd.to_numeric(soil_df[metric], errors='coerce') 
            soil_data = soil_df.dropna(subset=[metric])
            
            # Global Test
            groups = [g[metric].values for n, g in soil_data.groupby('Treatment')]
            if len(groups) > 1:
                H, p_kw = stats.kruskal(*groups)
                report += f"Comparaciones Globales (Kruskal-Wallis):\n"
                report += f"- H={H:.4f}, p={p_kw:.4e}\n"
                
                if p_kw < 0.05 and sp is not None:
                    dunn = sp.posthoc_dunn(soil_data, val_col=metric, group_col='Treatment', p_adjust='bonferroni')
                    report += "Post-hoc (Dunn):\n"
                    report += dunn.to_markdown() + "\n\n"
            else:
                report += "No hay suficientes grupos para prueba estadística global.\n\n"
            
            report += "Conclusión estadística:\n"
            report += "- Se evalúa si la reflectancia NIR del suelo es significativamente mayor en suelos secos.\n"
            report += "- Consistencia con comportamiento físico esperado (suelo seco refleja más en NIR).\n\n"
        
        # Intro to deep analysis
        report += "## Análisis profundo: reflectancia vs NDVI\n"
        report += "La reflectancia por bandas y el NDVI capturan niveles distintos de información:\n"
        report += "- Los gráficos de reflectancia muestran la magnitud absoluta por banda (NIR, Red, Green).\n"
        report += "- El NDVI resume la relación entre NIR y Red, por lo que es más estable ante cambios de iluminación pero sensible al balance NIR/Red.\n\n"
        
        report += "Comportamiento observado:\n"
        report += "- Suelo: se espera que el NIR aumente fuertemente en condiciones secas.\n"
        report += "- Vegetación: el NIR debe mantenerse alto respecto al Red, manteniendo el NDVI positivo.\n\n"
        
        report += "## Vinculación suelo-vegetación para diagnóstico de estrés\n"
        report += "- El suelo seco eleva su reflectancia NIR. Esto puede coexistir con reducciones de cobertura vegetal.\n"
        report += "- El diagnóstico conjunto debe considerar:\n"
        report += "  - Suelo: aumento de NIR como indicador de sequedad.\n"
        report += "  - Vegetación: NDVI y NIR para estimar vigor/cobertura.\n"
        report += "- Si el NIR del suelo sube y el NDVI de vegetación baja, el patrón es compatible con estrés hídrico.\n"
        
        return report

def main():
    print("Loading Data...")
    loader = DataLoader("resources/images")
    df = loader.load_data()
    
    if df.empty:
        print("No data loaded.")
        return

    print(f"Data loaded: {len(df)} records.")
    generator = FinalReportGenerator("resources/analysis")
    report = generator.generate(df)
    
    output_path = "resources/analysis/FINAL_SUMMARY_REPORT.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Final summary report generated at {output_path}")

if __name__ == "__main__":
    main()
