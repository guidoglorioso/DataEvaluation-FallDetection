import numpy as np
from scipy.signal import resample_poly
from .utils import obtener_relacion, calcular_altura, filtro_mediana, extraer_features, rotar_ejes, obtener_indice_mayor_modulo, centrar_datos
"""
Flujo principal:

-> Se reciben los datos.
-> Se extraen los relevante.
-> Se procesan para estar en magnitud correspondiente al modelo.
-> Se elije la estrategia de input a los modelos (Acelerometro y Presion)
    |-> Se recortan los vectores.
    |-> Se Centran los eventos. 
-> Se obtinen muestras listas para ingresar al modelo. Pueden ser N muestras distintas.
-> Se ingresan en ambos modelos las muestras de cada uno.
-> Se evalua el resultado (combinacion de modelos)
-> Se toma una desicion al respecto.

"""


##############################################################
## Defines
##############################################################


# Configuración Acelerómetro
LEN_ACELEROMETRO = 520                 # Cantidad final de muestras para el modelo (10.4 s @ 50 Hz)
RANGO_DINAMICO_ACELEROMETRO_DATASET = 8.0  # g
FS_ACELEROMETRO_DATASET = 50.0         # Hz
SIZEOF_ACELEROMETRO = 16               # bits por palabra
TIEMPO_FRAME = 10.4                    # segundos (520 muestras @ 50 Hz)
FS_ACEL_HARDWARE = 50.0                # Hz original de telemetría de hardware
N_MUESTRAS_MIN_ACEL = 520              # Muestras para 520 @ 50 Hz (sin downsampling)

# Configuración Barómetro
LEN_BAROMETRO = 130                    # Cantidad final de muestras para el modelo (8.125 s @ 16 Hz)
FS_BAROMETRO_DATASET = 16.0            # Hz
FS_PRESS_HARDWARE = 16.0               # Hz original de telemetría de hardware
N_MUESTRAS_MIN_BARO = 130              # Muestras para 130 @ 16 Hz (sin downsampling)
WINDOW_FILTER_MEDIAN = 20              # Tamaño de ventana filtro de mediana

# Matriz de rotación de ejes para alinear el acelerómetro físico al sistema del modelo
MATRIZ_ROTACION = np.array([
    [ 0.4578, -0.4234,  0.7817],
    [ 0.0603,  0.8921,  0.4479],
    [-0.8870, -0.1579,  0.4339]
], dtype=np.float32)

##############################################################
## Pipeline
##############################################################

def procesar_evento(payload, modelo_acelerometro, modelo_altitud):
    # 1. Extraccion de parametros
    header = payload.get("header")
    timeseries = payload.get("timeseries")

    if not header or not timeseries:
        raise ValueError("El payload esta incompleto.")

    datos_acelerometro_json = timeseries.get("accelerometer")
    datos_altitud_json = timeseries.get("altitud")

    if not datos_acelerometro_json or not datos_altitud_json:
        raise ValueError("No se encontraron datos de acelerometro/Barometro en la seccion 'timeseries'.")

    # 2. Extraccion de variables 
    x = datos_acelerometro_json.get("data_acel_x")
    y = datos_acelerometro_json.get("data_acel_y")
    z = datos_acelerometro_json.get("data_acel_z")

    presion = datos_altitud_json.get("press")
    temp = datos_altitud_json.get("temp")

    fs_acel = float(header.get("fs_acel"))
    dinamic_range = float(header.get("din_range_acel"))
    fs_press = float(header.get("fs_press"))

    if any(value is None for value in (x, y, z, fs_acel, dinamic_range, fs_press, presion, temp)):
        raise ValueError("No se encontraron los valores esperados.")

    # 3. Procesamiento datos acelerometro
    datos_acelerometro = np.column_stack((x, y, z))
    datos_procesados = pipeline_acelerometro_magnitud(datos_acelerometro, din_range=dinamic_range, matriz_rot=MATRIZ_ROTACION)

    # Enmarcar, centrar y remuestrear (calcula internamente el punto de mayor modulo)
    inputs, info_acel = pipeline_acelerometro_frames(
        datos_procesados, 
        fs_in=fs_acel, 
        centrado_absoluto=True, 
        return_info=True
    )
    probabilidades_caida_acel = modelo_acelerometro(inputs, training=False).numpy()

    # 4. Procesamiento datos barometro
    # Expandir temperatura a vector si viene como escalar
    if isinstance(temp, (int, float)):
        temp_vec = np.full(len(presion), float(temp))
    elif isinstance(temp, list) and len(temp) != len(presion) and len(temp) > 0:
        temp_vec = np.full(len(presion), float(temp[0]))
    else:
        temp_vec = np.array(temp)

    datos_presion = np.column_stack((presion, temp_vec))

    frame = pipeline_barometro_frames(
        datos_presion, 
        fs_in=fs_press, 
        centro_ref=info_acel
    )

    # Proceso las features de altura
    inputs_baro = pipeline_barometro_features(frame)

    probabilidades_caida_altitud = modelo_altitud.predict_proba(inputs_baro)[:, 1:2]

    K = 0.4
    pred = (probabilidades_caida_altitud * K + probabilidades_caida_acel * (1.0 - K))
    
    print(f"Valor pred: {pred[0]}")
    print(f"Valor accel: {probabilidades_caida_acel}, Valor bar: {probabilidades_caida_altitud}")
    
    return pred[0]



##############################################################
## Funciones
##############################################################



##############################################################
## Funciones
##############################################################

def pipeline_acelerometro_magnitud(
    acel_data: np.ndarray, 
    din_range: float, 
    matriz_rot: np.ndarray = None, 
    **kwargs
) -> np.ndarray:
    """
    Realiza el acondicionamiento de los datos en el pipeline del acelerometro ajustando 
    su magnitud, resolucion y orientacion.
    
    Aplica:
    1. Rotacion ortogonal de ejes al principio para alinear el sistema fisico con el modelo.
    2. Conversion de cuentas de ADC a unidades de gravedad (g).
    (El resampleo a 40 Hz se realiza en la etapa de frames).
    
    Args:
        acel_data (np.ndarray): Matriz de datos crudos (N, 3).
        din_range (float): Rango dinamico en g (+-2, +-4, +-8, +-16).
        matriz_rot (np.ndarray, optional): Matriz de rotacion 3x3. Si es None, usa MATRIZ_ROTACION de config.
        
    Returns:
        np.ndarray: Datos rotados y expresados en g (N, 3).
    """
    ## 1. Chequeo de datos validos
    if acel_data.ndim != 2 or acel_data.shape[1] != 3:
        raise ValueError(f"Error de dimensiones: Se esperaba (N, 3), pero se recibio {acel_data.shape}")
        
    if abs(din_range) not in [2.0, 4.0, 8.0, 16.0]:
        raise ValueError(f"Error de rango: {din_range}g no es valido. Debe ser +-2g, +-4g, +-8g o +-16g.")

    # 2. Rotacion de ejes al principio
    R = matriz_rot if matriz_rot is not None else MATRIZ_ROTACION
    proces_data = rotar_ejes(acel_data.astype(np.float64, copy=True), R)

    ## 3. Ajuste de tamano de palabra a magnitud (g)
    sizeof_data = kwargs.get('sizeof_data', SIZEOF_ACELEROMETRO)
    cuenta_maxima = (2**sizeof_data - 1) // 2 

    proces_data = (proces_data * (din_range / cuenta_maxima)).astype(np.float32)

    return proces_data


def pipeline_acelerometro_frames(
    acel_data: np.ndarray, 
    fs_in: float = FS_ACEL_HARDWARE, 
    idx_centro: int | dict | None = None,
    centrado_absoluto: bool = True,
    return_info: bool = False,
    **kwargs
) -> np.ndarray | tuple[np.ndarray, dict]:
    """
    Define como se seleccionan, centran y remuestrean los datos del acelerometro 
    para ingresarlos al modelo de inferencia.
    
    Aplica:
    1. Calculo interno del indice central por mayor modulo (si no se proporciona idx_centro
       y centrado_absoluto es True). Si centrado_absoluto es False, se aplica crop central.
    2. Centrado modular con ventana de tiempo de referencia (ej. 650 muestras a 50 Hz = 13 s).
    3. Remuestreo a la frecuencia esperada por el modelo (40 Hz -> 520 muestras).
    4. Dimension de lote (1, LEN_ACELEROMETRO, 3).
    
    Args:
        acel_data (np.ndarray): Matriz de datos procesados en magnitud (N, 3).
        fs_in (float): Frecuencia de muestreo original (por defecto 50 Hz).
        idx_centro (int, dict, optional): Indice central especifico o referencia previa.
        centrado_absoluto (bool): Si es True y idx_centro es None, calcula internamente
                                  el indice de mayor modulo para centrar el impacto.
        return_info (bool): Si es True, retorna tambien el diccionario de info de centrado.
        
    Returns:
        np.ndarray o tuple[np.ndarray, dict]: Tensor de forma (1, LEN_ACELEROMETRO, 3) y opcionalmente info_dict.
    """
    fs_out = kwargs.get('fs_acelerometro_modelo', FS_ACELEROMETRO_DATASET)
    len_final = kwargs.get('len_input_acelerometro_modelo', LEN_ACELEROMETRO)
    
    # Calcular cantidad de muestras requeridas a la frecuencia de entrada para cubrir la ventana (13 s)
    n_muestras_min = int(np.round(len_final * (fs_in / fs_out)))

    # Calcular el centro dentro de la funcion si corresponde
    if idx_centro is None and centrado_absoluto:
        idx_centro = obtener_indice_mayor_modulo(acel_data)

    # 1. Centrado modular (con padding interno si es necesario)
    frame_pre, info = centrar_datos(acel_data, n_muestras_min=n_muestras_min, centro_ref=idx_centro)

    # 2. Resampleo a la frecuencia del dataset/modelo si difiere
    if fs_in != fs_out:
        up, down = obtener_relacion(fs_out, fs_in)
        frame_resampled = resample_poly(frame_pre, up, down, axis=0)
    else:
        frame_resampled = frame_pre

    # Ajuste de longitud exacta por redondeo del filtro
    if len(frame_resampled) > len_final:
        frame_resampled = frame_resampled[:len_final]
    elif len(frame_resampled) < len_final:
        pad_der = len_final - len(frame_resampled)
        pad_bloque = np.tile(frame_resampled[-1:], (pad_der, 1))
        frame_resampled = np.vstack([frame_resampled, pad_bloque])

    # 3. Batch dimension
    batch_data = np.expand_dims(frame_resampled, axis=0)

    if return_info:
        return batch_data, info
    return batch_data


def pipeline_barometro_frames(
    bar_data: np.ndarray, 
    fs_in: float = FS_PRESS_HARDWARE, 
    centro_ref: int | dict | None = None,
    return_info: bool = False,
    **kwargs
) -> np.ndarray | tuple[np.ndarray, dict]:
    """
    Selecciona, centra y remuestrea los datos de barometro (presion y temperatura).
    
    Aplica:
    1. Centrado modular (adaptable a 1D o 2D, sincronizable proporcionalmente con la referencia del acelerometro).
    2. Remuestreo a 10 Hz preservando el nivel DC continuo mediante resample_poly con padtype='line'.
    
    Args:
        bar_data (np.ndarray): Matriz 2D de [presion, temperatura] o 1D [presion].
        fs_in (float): Frecuencia de muestreo de entrada (por defecto 16 Hz).
        centro_ref (int, dict, optional): Referencia de centrado (ej. info dict devuelto por centrar_datos de acel).
        return_info (bool): Si es True, retorna tambien info_dict.
        
    Returns:
        np.ndarray o tuple[np.ndarray, dict]: Frame de dimensiones (LEN_BAROMETRO, canales) a 10 Hz.
    """
    fs_out = kwargs.get('fs_barometro_modelo', FS_BAROMETRO_DATASET)
    len_final = kwargs.get('len_input_barometro_modelo', LEN_BAROMETRO)

    # Calcular cantidad de muestras requeridas a la frecuencia de entrada (ej. 208 muestras a 16 Hz para 13 s)
    n_muestras_min = int(np.round(len_final * (fs_in / fs_out)))

    # 1. Centrado modular
    frame_pre, info = centrar_datos(bar_data, n_muestras_min=n_muestras_min, centro_ref=centro_ref)

    # 2. Resampleo a fs_out (10 Hz) preservando nivel continuo
    if fs_in != fs_out:
        up, down = obtener_relacion(fs_out, fs_in)
        frame_resampled = resample_poly(frame_pre, up, down, axis=0, padtype='line')
    else:
        frame_resampled = frame_pre

    # Ajuste de longitud exacta
    if len(frame_resampled) > len_final:
        frame_resampled = frame_resampled[:len_final]
    elif len(frame_resampled) < len_final:
        pad_der = len_final - len(frame_resampled)
        pad_bloque = np.tile(frame_resampled[-1:], (pad_der, 1))
        frame_resampled = np.vstack([frame_resampled, pad_bloque])

    if return_info:
        return frame_resampled, info
    return frame_resampled


def pipeline_barometro_features(bar_data: np.ndarray, **kwargs) -> np.ndarray:
    """ 
    Calcula la altura y extrae las features de la senal barometrica.
    """
    if not isinstance(bar_data, np.ndarray):
        raise TypeError(f"Error: bar_data debe ser un numpy.ndarray, se recibio {type(bar_data)}.")
    
    if bar_data.size == 0:
        raise ValueError("Error: El arreglo bar_data esta vacio.")
        
    if bar_data.ndim < 2 or bar_data.shape[1] < 2:
        raise ValueError(f"Error: bar_data debe tener al menos dos columnas (presion y temperatura). Shape actual: {bar_data.shape}")

    window_altura = kwargs.get("window_filter", WINDOW_FILTER_MEDIAN)
    altura = calcular_altura(bar_data)
    altura_filtrada = filtro_mediana(altura, window_altura)
    features = extraer_features(altura_filtrada)

    return features


# ### OTROS


# # Los datos del Gyro se reciben en °/s, el dataset maneja datos en °/s(dps)
# # Los rangos dinamicos del sensor son: 125dps | 250dps | 500dps | 1000dps | 2000dps 
# # El rango dinamico del dataset es: 2000dps

