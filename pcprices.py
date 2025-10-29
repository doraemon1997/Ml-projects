import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# Lista de features necesarias para la predicción
features = ['release_year', 'cpu_tier', 'cpu_cores', 'cpu_threads', 'cpu_base_ghz', 
           'cpu_boost_ghz', 'gpu_tier', 'vram_gb', 'ram_gb', 'storage_gb']

def predict_laptop_price(
    release_year: int,
    cpu_tier: int,
    cpu_cores: int,
    cpu_threads: int,
    cpu_base_ghz: float,
    cpu_boost_ghz: float,
    gpu_tier: int,
    vram_gb: float,
    ram_gb: int,
    storage_gb: int
) -> float:
    """
    Predice el precio de una laptop basado en sus especificaciones.
    
    Parámetros:
    - release_year: Año de lanzamiento (ej: 2023)
    - cpu_tier: Nivel/tier del CPU (1-10)
    - cpu_cores: Número de núcleos
    - cpu_threads: Número de hilos
    - cpu_base_ghz: Frecuencia base en GHz
    - cpu_boost_ghz: Frecuencia turbo en GHz
    - gpu_tier: Nivel/tier de la GPU (1-10)
    - vram_gb: Memoria de video en GB
    - ram_gb: Memoria RAM en GB
    - storage_gb: Almacenamiento en GB
    
    Retorna:
    - float: Precio predicho en la moneda original del dataset
    """
    # Cargar el modelo si no está en memoria
    try:
        model = joblib.load('laptop_price_model.joblib')
    except:
        raise Exception("El modelo no está guardado. Ejecuta primero el notebook para entrenar y guardar el modelo.")

    # Crear un DataFrame con una sola fila para la predicción
    input_data = pd.DataFrame([[
        release_year, cpu_tier, cpu_cores, cpu_threads,
        cpu_base_ghz, cpu_boost_ghz, gpu_tier, vram_gb,
        ram_gb, storage_gb
    ]], columns=features)
    
    # Realizar la predicción
    predicted_price = model.predict(input_data)[0]
    
    return predicted_price
