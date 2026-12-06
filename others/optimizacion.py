"""
Módulo de Optimización de Rotación 3D para Acelerómetro.

Proporciona herramientas para calibrar y optimizar de forma continua
la matriz de rotación espacial R en SO(3) mediante búsqueda direccional y
descenso de gradiente, maximizando el F1-Score de clasificación sobre el modelo.
"""

import os
from typing import Dict, Tuple, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


def euler_a_matriz_rotacion(theta_x: float, theta_y: float, theta_z: float, en_grados: bool = True) -> np.ndarray:
    """
    Construye una matriz de rotación 3D ortogonal con determinante +1 (SO(3))
    a partir de tres ángulos de Euler (rotaciones intrínsecas/extrínsecas X -> Y -> Z).
    
    Por definición matemática de SO(3):
    - R^T * R = I (ortogonalidad)
    - det(R) = +1 (preservación de orientación sin inversión)
    - ||R * v|| = ||v|| (preservación estricta de módulo / norma euclidiana)

    Parámetros:
    -----------
    theta_x : float
        Ángulo de rotación alrededor del eje X.
    theta_y : float
        Ángulo de rotación alrededor del eje Y.
    theta_z : float
        Ángulo de rotación alrededor del eje Z.
    en_grados : bool, opcional (default=True)
        Si True, los ángulos se reciben en grados y se convierten a radianes.

    Retorna:
    --------
    R : np.ndarray
        Matriz de rotación ortonormal de 3x3.
    """
    if en_grados:
        rx = np.deg2rad(theta_x)
        ry = np.deg2rad(theta_y)
        rz = np.deg2rad(theta_z)
    else:
        rx, ry, rz = theta_x, theta_y, theta_z

    # Rotación eje X
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(rx), -np.sin(rx)],
        [0.0, np.sin(rx), np.cos(rx)]
    ], dtype=np.float32)

    # Rotación eje Y
    Ry = np.array([
        [np.cos(ry), 0.0, np.sin(ry)],
        [0.0, 1.0, 0.0],
        [-np.sin(ry), 0.0, np.cos(ry)]
    ], dtype=np.float32)

    # Rotación eje Z
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0.0],
        [np.sin(rz), np.cos(rz), 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    # R = Rz * Ry * Rx
    return Rz @ Ry @ Rx


def rotar_ejes_batch(datos: np.ndarray, matriz_rot: np.ndarray) -> np.ndarray:
    """
    Aplica una matriz de rotación 3x3 a un lote 3D de series temporales de acelerometría.
    
    Parámetros:
    -----------
    datos : np.ndarray
        Matriz de aceleración de dimensiones (N, timesteps, 3) o (timesteps, 3).
    matriz_rot : np.ndarray
        Matriz de rotación ortogonal de 3x3.
        
    Retorna:
    --------
    datos_rotados : np.ndarray
        Señales transformadas preservando exactamente la forma original y norma temporal.
    """
    is_4d = (datos.ndim == 4)
    if is_4d:
        datos_3d = datos.squeeze(axis=-1)
    else:
        datos_3d = datos

    datos_rotados = np.matmul(datos_3d, matriz_rot)

    if is_4d:
        datos_rotados = np.expand_dims(datos_rotados, axis=-1)

    return datos_rotados.astype(np.float32)


def calcular_metricas_clasificacion(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.3) -> Dict[str, Any]:
    """
    Calcula F1-Score, Precisión, Recall (Sensibilidad), Especificidad, Accuracy
    y un Soft F1 continuo para guiar la optimización.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob > threshold).astype(int)

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    especificidad = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    accuracy = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Soft F1 continuo para romper empates y proporcionar gradiente en mesetas
    tp_soft = float(np.sum(y_true * y_prob))
    fp_soft = float(np.sum((1.0 - y_true) * y_prob))
    fn_soft = float(np.sum(y_true * (1.0 - y_prob)))
    denom_soft = (2.0 * tp_soft + fp_soft + fn_soft)
    f1_soft = float((2.0 * tp_soft) / denom_soft) if denom_soft > 0 else 0.0

    # Score combinado: F1 discreto principal + pequeño término continuo para resolver empates
    score_optimizacion = f1 + (1e-4 * f1_soft)

    return {
        "f1": f1,
        "f1_soft": f1_soft,
        "score": score_optimizacion,
        "precision": precision,
        "recall": recall,
        "especificidad": especificidad,
        "accuracy": accuracy,
        "cm": cm,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "y_pred": y_pred,
        "y_prob": y_prob
    }


def _evaluar_modelo(
    theta: Tuple[float, float, float],
    data: np.ndarray,
    tags: np.ndarray,
    model: Any,
    threshold: float
) -> Dict[str, Any]:
    """Evalúa el modelo para una terna angular de Euler específica."""
    R = euler_a_matriz_rotacion(theta[0], theta[1], theta[2], en_grados=True)
    data_rot = rotar_ejes_batch(data, R)
    y_prob = model(data_rot, training=False).numpy().ravel()
    return calcular_metricas_clasificacion(tags, y_prob, threshold=threshold)


def optimizar_rotacion_acelerometro(
    data: np.ndarray,
    tags: np.ndarray,
    model: Any,
    threshold: float = 0.3,
    test_size: float = 0.2,
    random_state: int = 42,
    step_size_deg: float = 5.0,
    min_step_deg: float = 0.25,
    max_iter: int = 60,
    verbose: int = 1,
    graficar: bool = True,
    save_fig_path: Optional[str] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Optimiza iterativamente la matriz de rotación de coordenadas 3D para el modelo de acelerómetro
    utilizando búsqueda direccional y descenso de gradiente para maximizar el F1-Score.

    Si una dirección de rotación produce una mejora sobre el conjunto de entrenamiento,
    el algoritmo continúa rotando en ese sentido (búsqueda de línea acelerada) hasta agotar
    la ganancia antes de cambiar de eje.

    Parámetros:
    -----------
    data : np.ndarray
        Array 3D con datos de acelerómetro sin rotar, de dimensiones (N, timesteps=520, 3).
    tags : np.ndarray
        Vector 1D con las etiquetas reales (1: Caída, 0: No Caída).
    model : tf.keras.Model
        Modelo convolucional entrenado (`modelo_acelerometro.keras`).
    threshold : float, opcional (default=0.3)
        Umbral de decisión de clasificación binaria para el cálculo del F1-Score.
    test_size : float, opcional (default=0.2)
        Proporción del conjunto de prueba independiente para evaluar generalización (default 20%).
    random_state : int, opcional (default=42)
        Semilla para garantizar reproducibilidad en la partición estratificada.
    step_size_deg : float, opcional (default=5.0)
        Paso angular inicial en grados para explorar rotaciones.
    min_step_deg : float, opcional (default=0.25)
        Paso angular mínimo para criterio de parada por convergencia.
    max_iter : int, opcional (default=60)
        Número máximo de iteraciones de optimización.
    verbose : int, opcional (default=1)
        Nivel de detalle de impresión (1: detallado, 0: silencioso).
    graficar : bool, opcional (default=True)
        Si True, genera los gráficos de convergencia y matrices de confusión Antes vs Después.
    save_fig_path : str, opcional
        Ruta opcional para guardar la figura de convergencia generada.

    Retorna:
    --------
    R_optima : np.ndarray
        Matriz ortonormal 3x3 de rotación unitaria óptima en SO(3).
    info_opt : dict
        Diccionario con métricas, historial, ángulos óptimos y conjuntos divididos:
        - 'matriz_rotacion': R_optima
        - 'angulos_optimos_deg': (theta_x, theta_y, theta_z) en grados
        - 'train_inicial': métricas en Train con R = Identidad
        - 'train_final': métricas en Train con R = R_optima
        - 'test_inicial': métricas en Test con R = Identidad
        - 'test_final': métricas en Test con R = R_optima
        - 'historial': pd.DataFrame con la trayectoria paso a paso
        - 'data_train', 'data_test', 'tags_train', 'tags_test'
    """
    if verbose:
        print("=" * 85)
        print("OPTIMIZACIÓN DE ROTACIÓN 3D PARA ACELERÓMETRO (SO(3) - F1-SCORE)")
        print("=" * 85)
        print(f"Total registros: {len(tags)} | Caídas: {int(np.sum(tags == 1))} | No Caídas: {int(np.sum(tags == 0))}")
        print(f"Parámetros: Umbral = {threshold} | Test Size = {test_size:.0%} | Seed = {random_state}")
        print(f"Paso inicial = {step_size_deg} deg | Paso mínimo = {min_step_deg} deg | Max Iter = {max_iter}")

    # 1. Partición Estratificada Reproducible Train (80%) / Test (20%)
    indices = np.arange(len(tags))
    idx_train, idx_test = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=tags
    )

    data_train, tags_train = data[idx_train], tags[idx_train]
    data_test, tags_test = data[idx_test], tags[idx_test]

    if verbose:
        print(f"División de datos:")
        print(f" - Train ({(1-test_size)*100:.0f}%): {len(tags_train)} muestras ({int(np.sum(tags_train==1))} caídas, {int(np.sum(tags_train==0))} no caídas)")
        print(f" - Test  ({test_size*100:.0f}%): {len(tags_test)} muestras ({int(np.sum(tags_test==1))} caídas, {int(np.sum(tags_test==0))} no caídas)\n")

    # 2. Estado Inicial: theta = (0, 0, 0) -> R = Identidad
    theta_actual = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    step = float(step_size_deg)

    res_train_init = _evaluar_modelo(theta_actual, data_train, tags_train, model, threshold)
    res_test_init = _evaluar_modelo(theta_actual, data_test, tags_test, model, threshold)

    mejor_score = res_train_init["score"]
    mejor_f1_train = res_train_init["f1"]
    mejor_theta = theta_actual.copy()

    # Direcciones canónicas de perturbación angular (+X, -X, +Y, -Y, +Z, -Z)
    direcciones = [
        np.array([ 1.0,  0.0,  0.0]),
        np.array([-1.0,  0.0,  0.0]),
        np.array([ 0.0,  1.0,  0.0]),
        np.array([ 0.0, -1.0,  0.0]),
        np.array([ 0.0,  0.0,  1.0]),
        np.array([ 0.0,  0.0, -1.0])
    ]

    historial = []
    historial.append({
        "iter": 0,
        "theta_x": 0.0,
        "theta_y": 0.0,
        "theta_z": 0.0,
        "step_deg": step,
        "f1_train": res_train_init["f1"],
        "precision_train": res_train_init["precision"],
        "recall_train": res_train_init["recall"],
        "f1_test": res_test_init["f1"],
        "precision_test": res_test_init["precision"],
        "recall_test": res_test_init["recall"],
        "accion": "Inicio (Identidad)"
    })

    if verbose:
        print(f"[Iter 0] Inicio (R=I) -> Train F1: {res_train_init['f1']:.4f} (Rec: {res_train_init['recall']:.2f}, Prec: {res_train_init['precision']:.2f}) | Test F1: {res_test_init['f1']:.4f}")

    # 3. Ciclo de Optimización Iterativa
    for it in range(1, max_iter + 1):
        hubo_mejora = False
        mejor_direccion = None
        mejor_score_candidato = mejor_score
        mejor_theta_candidato = None

        # Evaluar gradiente / ganancia en cada eje
        for d in direcciones:
            theta_cand = theta_actual + (step * d)
            res_cand = _evaluar_modelo(theta_cand, data_train, tags_train, model, threshold)

            if res_cand["score"] > mejor_score_candidato:
                mejor_score_candidato = res_cand["score"]
                mejor_theta_candidato = theta_cand.copy()
                mejor_direccion = d
                hubo_mejora = True

        if hubo_mejora and mejor_direccion is not None:
            # "Si ves que mejora en una dirección, continúa la rotación en ese sentido"
            # Búsqueda de línea acelerada en la dirección ganadora
            theta_actual = mejor_theta_candidato.copy()
            mejor_score = mejor_score_candidato

            pasos_consecutivos = 1
            while True:
                theta_sig = theta_actual + (step * mejor_direccion)
                res_sig = _evaluar_modelo(theta_sig, data_train, tags_train, model, threshold)
                if res_sig["score"] > mejor_score:
                    theta_actual = theta_sig.copy()
                    mejor_score = res_sig["score"]
                    pasos_consecutivos += 1
                else:
                    break

            mejor_theta = theta_actual.copy()
            res_train_curr = _evaluar_modelo(theta_actual, data_train, tags_train, model, threshold)
            res_test_curr = _evaluar_modelo(theta_actual, data_test, tags_test, model, threshold)
            mejor_f1_train = res_train_curr["f1"]

            historial.append({
                "iter": it,
                "theta_x": float(np.round(theta_actual[0], 2)),
                "theta_y": float(np.round(theta_actual[1], 2)),
                "theta_z": float(np.round(theta_actual[2], 2)),
                "step_deg": float(step),
                "f1_train": res_train_curr["f1"],
                "precision_train": res_train_curr["precision"],
                "recall_train": res_train_curr["recall"],
                "f1_test": res_test_curr["f1"],
                "precision_test": res_test_curr["precision"],
                "recall_test": res_test_curr["recall"],
                "accion": f"Avanzar {pasos_consecutivos} paso(s)"
            })

            if verbose:
                print(f"[Iter {it:02d}] Mejora en rotación -> theta: ({theta_actual[0]:.1f} deg, {theta_actual[1]:.1f} deg, {theta_actual[2]:.1f} deg) | Train F1: {res_train_curr['f1']:.4f} (Rec: {res_train_curr['recall']:.2f}) | Test F1: {res_test_curr['f1']:.4f}")

        else:
            # Si ningún eje mejora con el paso actual, reducir el paso angular (decay)
            step *= 0.5
            if verbose >= 2:
                print(f"[Iter {it:02d}] Sin mejora -> reduciendo paso angular a {step:.2f} deg")

            if step < min_step_deg:
                if verbose:
                    print(f"\n[Convergencia] Paso angular ({step:.3f} deg) menor a tolerancia mínima ({min_step_deg} deg). Optimización finalizada.")
                break

    # 4. Evaluación Final con Matriz Óptima
    R_optima = euler_a_matriz_rotacion(mejor_theta[0], mejor_theta[1], mejor_theta[2], en_grados=True)

    # Verificación de propiedades de rotación unitaria SO(3)
    es_ortogonal = np.allclose(R_optima.T @ R_optima, np.eye(3), atol=1e-5)
    det_unitario = np.isclose(np.linalg.det(R_optima), 1.0, atol=1e-5)

    res_train_final = _evaluar_modelo(mejor_theta, data_train, tags_train, model, threshold)
    res_test_final = _evaluar_modelo(mejor_theta, data_test, tags_test, model, threshold)

    df_historial = pd.DataFrame(historial)

    if verbose:
        print("\n" + "=" * 85)
        print("RESULTADOS FINALES DE LA OPTIMIZACIÓN DE ROTACIÓN")
        print("=" * 85)
        print(f"Ángulos Óptimos encontrados: thetax = {mejor_theta[0]:.2f} deg, thetay = {mejor_theta[1]:.2f} deg, thetaz = {mejor_theta[2]:.2f} deg")
        print(f"Propiedades SO(3): Ortogonal = {es_ortogonal} | det(R) = {np.linalg.det(R_optima):.4f} (Unitaria en módulo)")
        print("\nMatriz de Rotación Óptima R:")
        print(np.round(R_optima, 4))
        print("-" * 85)
        print(f"{'Conjunto':<10} | {'Métrica':<15} | {'Inicial (R = I)':<18} | {'Óptimo (R = R_opt)':<18} | {'Ganancia':<10}")
        print("-" * 85)
        print(f"{'TRAIN':<10} | {'F1-Score':<15} | {res_train_init['f1']:<18.4f} | {res_train_final['f1']:<18.4f} | {res_train_final['f1'] - res_train_init['f1']:+.4f}")
        print(f"{'TRAIN':<10} | {'Recall':<15} | {res_train_init['recall']:<18.4f} | {res_train_final['recall']:<18.4f} | {res_train_final['recall'] - res_train_init['recall']:+.4f}")
        print(f"{'TRAIN':<10} | {'Precisión':<15} | {res_train_init['precision']:<18.4f} | {res_train_final['precision']:<18.4f} | {res_train_final['precision'] - res_train_init['precision']:+.4f}")
        print(f"{'TRAIN':<10} | {'Especificidad':<15} | {res_train_init['especificidad']:<18.4f} | {res_train_final['especificidad']:<18.4f} | {res_train_final['especificidad'] - res_train_init['especificidad']:+.4f}")
        print("-" * 85)
        print(f"{'TEST':<10} | {'F1-Score':<15} | {res_test_init['f1']:<18.4f} | {res_test_final['f1']:<18.4f} | {res_test_final['f1'] - res_test_init['f1']:+.4f}")
        print(f"{'TEST':<10} | {'Recall':<15} | {res_test_init['recall']:<18.4f} | {res_test_final['recall']:<18.4f} | {res_test_final['recall'] - res_test_init['recall']:+.4f}")
        print(f"{'TEST':<10} | {'Precisión':<15} | {res_test_init['precision']:<18.4f} | {res_test_final['precision']:<18.4f} | {res_test_final['precision'] - res_test_init['precision']:+.4f}")
        print(f"{'TEST':<10} | {'Especificidad':<15} | {res_test_init['especificidad']:<18.4f} | {res_test_final['especificidad']:<18.4f} | {res_test_final['especificidad'] - res_test_init['especificidad']:+.4f}")
        print("=" * 85 + "\n")

    # 5. Generación de Gráficos si graficar=True
    if graficar:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Subplot 1: Curva de Convergencia F1
        ax1 = axes[0]
        ax1.plot(df_historial["iter"], df_historial["f1_train"], marker='o', color='#004b87', lw=2, label="Train F1 (80%)")
        ax1.plot(df_historial["iter"], df_historial["f1_test"], marker='s', color='#ea5814', lw=2, linestyle='--', label="Test F1 (20%)")
        ax1.set_title("Convergencia del F1-Score durante Optimización", fontsize=12, pad=10)
        ax1.set_xlabel("Iteración de Ajuste")
        ax1.set_ylabel("F1-Score")
        ax1.set_ylim([0.0, 1.05])
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="lower right")

        # Subplot 2: Evolución de Ángulos de Euler
        ax2 = axes[1]
        ax2.plot(df_historial["iter"], df_historial["theta_x"], label="thetax (Pitch)", color="#1f77b4", lw=1.5)
        ax2.plot(df_historial["iter"], df_historial["theta_y"], label="thetay (Roll)", color="#2ca02c", lw=1.5)
        ax2.plot(df_historial["iter"], df_historial["theta_z"], label="thetaz (Yaw)", color="#d62728", lw=1.5)
        ax2.set_title("Evolución de los Ángulos de Rotación 3D", fontsize=12, pad=10)
        ax2.set_xlabel("Iteración")
        ax2.set_ylabel("Ángulo [grados]")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(loc="best")

        # Subplot 3: Matriz de Confusión Test Antes vs Después
        ax3 = axes[2]
        cm_test_init = res_test_init["cm"]
        cm_test_final = res_test_final["cm"]
        sns.heatmap(
            cm_test_final, annot=True, fmt='d', cmap='Greens', cbar=False, ax=ax3,
            xticklabels=['Pred: NO', 'Pred: SÍ'],
            yticklabels=['Real: NO', 'Real: SÍ'],
            annot_kws={"size": 13, "weight": "bold"}
        )
        ax3.set_title(f"Matriz Confusión Test (F1: {res_test_init['f1']:.2f} -> {res_test_final['f1']:.2f})", fontsize=12, pad=10)
        ax3.set_ylabel("Etiqueta Verdadera")
        ax3.set_xlabel("Etiqueta Predicha")

        plt.tight_layout()
        if save_fig_path:
            plt.savefig(save_fig_path, dpi=150, bbox_inches='tight')
            if verbose:
                print(f"Figura guardada en: {save_fig_path}")
        plt.show()

    info_opt = {
        "matriz_rotacion": R_optima,
        "angulos_optimos_deg": (float(mejor_theta[0]), float(mejor_theta[1]), float(mejor_theta[2])),
        "es_ortogonal": es_ortogonal,
        "det": float(np.linalg.det(R_optima)),
        "train_inicial": res_train_init,
        "train_final": res_train_final,
        "test_inicial": res_test_init,
        "test_final": res_test_final,
        "historial": df_historial,
        "data_train": data_train,
        "data_test": data_test,
        "tags_train": tags_train,
        "tags_test": tags_test,
        "threshold": threshold
    }

    return R_optima, info_opt
