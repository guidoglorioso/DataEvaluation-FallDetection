import numpy as np
"""
Funcion que reduce dos numeros a su fraccion irreducible.
"""
def obtener_relacion(fs_out, fs_in):

    from fractions import Fraction

    ratio = Fraction(str(fs_out)) / Fraction(str(fs_in))
    return ratio.numerator, ratio.denominator


####
def calcular_asimetria(señales, axis=1):
    """
    Calcula la asimetría (skewness) de un conjunto de señales.
    Se suma un epsilon (1e-10) a la desviación estándar para evitar divisiones por cero 
    en caso de que alguna señal sea una línea recta constante.
    """
    mu = np.mean(señales, axis=axis, keepdims=True)
    sigma = np.std(señales, axis=axis, keepdims=True) + 1e-10 
    
    # E[(X - mu / sigma)^3]
    asimetria = np.mean(((señales - mu) / sigma)**3, axis=axis)
    return asimetria

def calcular_curtosis(señales, axis=1):
    """
    Calcula el exceso de curtosis de un conjunto de señales.
    Una distribución normal perfecta devolverá 0.
    """
    mu = np.mean(señales, axis=axis, keepdims=True)
    sigma = np.std(señales, axis=axis, keepdims=True) + 1e-10
    
    # E[(X - mu / sigma)^4] - 3
    curtosis = np.mean(((señales - mu) / sigma)**4, axis=axis) - 3.0
    return curtosis

def extraer_features(señal):
    """
    Extrae 11 features de una matriz de señales [numero_señales, muestras].
    Retorna una matriz de dimensiones [numero_señales, 11].
    """
    # 0. min
    f_min = np.min(señal)
    
    # 1. max
    f_max = np.max(señal)
    
    # 2. dif_altura
    f_dif_altura = f_max - f_min
    
    # 3. min_ubicacion
    f_min_ubicacion = np.argmin(señal)
    
    # 4. max_ubicacion
    f_max_ubicacion = np.argmax(señal)
    
    # 5. desvio
    f_desvio = np.std(señal)
    
    # 6. asimetria
    f_asimetria = calcular_asimetria(señal,axis=0)
    
    # 7. curtosis
    f_curtosis = calcular_curtosis(señal,axis=0)
    
    # 8. rms
    f_rms = np.sqrt(np.mean(señal**2))
    
    # 9. percentil90
    f_percentil90 = np.percentile(señal, 90 )
    
    # 10. percentil10
    f_percentil10 = np.percentile(señal, 10 )

    # 11. Media
    f_media = np.mean(señal)
    
    # Agrupación en la matriz final de salida [numero_señales, 11]
    # np.column_stack toma arreglos 1D y los apila como columnas de una matriz 2D
    matriz_features = np.column_stack((
        f_min,
        f_max,
        f_dif_altura,
        f_min_ubicacion,
        f_max_ubicacion,
        f_desvio,
        f_asimetria,
        f_curtosis,
        f_rms,
        f_percentil90,
        f_percentil10,
        f_media
    ))
    
    return matriz_features


def filtro_mediana(data, window = 10):
    """
    Filtro de mediana de ventana móvil.
    Modo 'valid': el array de salida será más corto que el de entrada (len(data) - window + 1).
    """
    data = np.asarray(data)
    output = []

    # Validamos que haya suficientes datos para al menos una ventana
    if window > len(data):
        return np.array([])

    for indx in range(window - 1, len(data)):
        window_slice = data[indx - window + 1 : indx + 1]
        
        sorted_data = np.sort(window_slice)
        output.append(sorted_data[window // 2])

    return np.array(output)


def calcular_altura(data):
    """
    Calcula la altura barométrica a partir de un stack de datos [presión, temperatura].
    """

    data = np.asarray(data)
    
    mask_validos = ~np.isnan(data[:, 0]) & ~np.isnan(data[:, 1])
    
    sensor_presion = data[mask_validos, 0]
    sensor_temp = data[mask_validos, 1]
    
    # Fórmula barométrica para cálculo de altitud
    altura = ((sensor_temp + 273.15) / 0.0065) * (1 - (sensor_presion / 1013.25)**0.19)
    
    return altura



def rotar_ejes(datos: np.ndarray, matriz_rot: np.ndarray) -> np.ndarray:
    """
    Aplica una matriz de rotacion/transformacion ortogonal a las senales de acelerometria.
    
    Args:
        datos (np.ndarray): Matriz de aceleracion (N, 3) o lote (Batch, N, 3).
        matriz_rot (np.ndarray): Matriz de rotacion de dimension 3x3.
        
    Returns:
        np.ndarray: Senales con los ejes transformados.
    """
    is_4d = (datos.ndim == 4)
    if is_4d:
        datos = datos.squeeze(axis=-1)
        
    datos_rotados = np.matmul(datos, matriz_rot)
    
    if is_4d:
        datos_rotados = np.expand_dims(datos_rotados, axis=-1)
        
    return datos_rotados


def obtener_indice_mayor_modulo(acc_data: np.ndarray) -> int:
    """
    Calcula el modulo triaxial y retorna el indice del valor maximo.
    
    Args:
        acc_data (np.ndarray): Matriz de aceleracion (N, 3).
        
    Returns:
        int: Indice correspondiente al mayor modulo.
    """
    mod = np.linalg.norm(acc_data, axis=1)
    return int(np.argmax(mod))

def centrar_datos(
    datos: np.ndarray, 
    n_muestras_min: int, 
    centro_ref: int | dict | None = None
) -> tuple[np.ndarray, dict]:
    """
    Centra y recorta una senal de longitud variable a exactamente n_muestras_min muestras.
    Funciona para datos 1D (N,), 2D (N, C) y 3D.
    
    - Si se provee centro_ref:
      * Si es int: se utiliza como el indice central de impacto/evento (centrado absoluto).
      * Si es dict (info de centrado previo): se escala proporcionalmente segun la relacion
        de muestras minimas: centro_calculado = round(centro_previo * (n_muestras_min / n_muestras_min_previo)).
      En ambos casos se aplica padding replicando los bordes si la ventana excede los limites.
    - Si NO se provee centro_ref (None):
      * Se asume como un crop desde el punto medio de la senal disponible (len(datos) // 2).
    
    Args:
        datos (np.ndarray): Arreglo de datos (acelerometro, barometro, etc.).
        n_muestras_min (int): Muestras requeridas en la ventana final.
        centro_ref (int, dict, optional): Indice central o diccionario de informacion previa.
        
    Returns:
        tuple[np.ndarray, dict]: (datos_centrados, info_dict)
    """
    N = len(datos)
    L = int(n_muestras_min)
    half = L // 2
    N_PAD_REF = 10

    if centro_ref is not None:
        if isinstance(centro_ref, dict):
            idx_prev = centro_ref.get("idx_centro", centro_ref.get("idx_max_orig", 0))
            if "n_orig" in centro_ref and centro_ref["n_orig"] > 0:
                relacion = float(N) / float(centro_ref["n_orig"])
            else:
                n_min_prev = centro_ref.get("n_muestras_min", L)
                relacion = float(L) / float(n_min_prev) if n_min_prev > 0 else 1.0
            idx_centro = int(np.round(idx_prev * relacion))
        else:
            idx_centro = int(centro_ref)
        centrado_absoluto = True
    else:
        idx_centro = N // 2
        centrado_absoluto = False

    ideal_start = idx_centro - half
    ideal_end = ideal_start + L

    ndim_orig = datos.ndim
    is_1d = (ndim_orig == 1)
    data_2d = datos[:, np.newaxis] if is_1d else datos

    if centrado_absoluto:
        pad_izq = max(0, -ideal_start)
        pad_der = max(0, ideal_end - N)

        real_start = max(0, ideal_start)
        real_end = min(N, ideal_end)

        segmento = data_2d[real_start:real_end]

        if pad_izq > 0:
            k = min(N_PAD_REF, N)
            ref_izq = data_2d[:k]
            reps = int(np.ceil(pad_izq / k))
            pad_bloque = np.tile(ref_izq, (reps, 1))[-pad_izq:]
            final = np.vstack([pad_bloque, segmento])
            estado = f"Centrado absoluto (padding inicio: {pad_izq} muestras)"
        else:
            final = segmento
            estado = "Centrado absoluto perfecto"

        if pad_der > 0:
            k = min(N_PAD_REF, N)
            ref_der = data_2d[-k:]
            reps = int(np.ceil(pad_der / k))
            pad_bloque = np.tile(ref_der, (reps, 1))[:pad_der]
            final = np.vstack([final, pad_bloque])
            estado = f"Centrado absoluto (padding final: {pad_der} muestras)"

        if len(final) > L:
            final = final[:L]
        elif len(final) < L and len(final) > 0:
            pad_extra = np.tile(final[-1:], (L - len(final), 1))
            final = np.vstack([final, pad_extra])

        nuevo_idx = half

    else:
        if N < L:
            pad_total = L - N
            pad_izq = pad_total // 2
            pad_der = pad_total - pad_izq
            final = np.pad(data_2d, ((pad_izq, pad_der), (0, 0)), mode="edge")
            real_start = 0
            real_end = N
            nuevo_idx = pad_izq + idx_centro
            estado = "Crop punto medio (senal corta, pad aplicado)"
        else:
            if ideal_start < 0:
                start_idx = 0
                end_idx = L
                estado = "Crop punto medio (tope inicio)"
            elif ideal_end > N:
                end_idx = N
                start_idx = N - L
                estado = "Crop punto medio (tope fin)"
            else:
                start_idx = ideal_start
                end_idx = ideal_end
                estado = "Crop punto medio perfecto"

            final = data_2d[start_idx:end_idx]
            real_start = start_idx
            real_end = end_idx
            pad_izq = 0
            pad_der = 0
            nuevo_idx = idx_centro - start_idx

    res = final[:, 0] if is_1d else final

    info = {
        "idx_centro": idx_centro,
        "n_orig": N,
        "n_muestras_min": L,
        "start": real_start,
        "end": real_end,
        "nuevo_idx": nuevo_idx,
        "pad_izq": pad_izq,
        "pad_der": pad_der,
        "estado": estado
    }

    return res, info


