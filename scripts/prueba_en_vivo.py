r"""
Lanzador rápido para la prueba en vivo (Parte 1: PD y Parte 2: LGD).

Cambia cualquier parámetro en la sección "PARÁMETROS PARA CAMBIAR EN VIVO",
guarda (Ctrl+S) y ejecuta desde la raíz del repositorio:
    .\.venv\Scripts\python.exe scripts\prueba_en_vivo.py

No modifica pd.yaml, lgd.yaml, modelos finales ni intercambio/pd_prueba.csv.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

# =============================================================================
# PARÁMETROS PARA CAMBIAR EN VIVO
# =============================================================================
PARTE = "lgd"                  # "pd" (Parte 1) | "lgd" (Parte 2)
USAR_DEMO = True              # True: rápido (< 30 s) | False: 100 % de los datos
FRACCION_DEMO = 0.2           # Fracción de entrenamiento cuando USAR_DEMO = True

# --- Hiperparámetros de la red neuronal ---
# Ganador PD  (Parte 1): [64],         relu, 0.0, sgd,  0.00954, 1.72e-6, 128
# Ganador LGD (Parte 2): [64, 32, 16], tanh, 0.1, adam, 0.00365, 2.89e-5, 128, bce
CAPAS_OCULTAS = [64]          # Ej: [], [32], [64], [64, 32], [128, 64], [64, 32, 16]
ACTIVACION = "relu"           # "relu" | "tanh" | "elu"
DROPOUT = 0.0                 # 0.0 a 0.8
OPTIMIZADOR = "sgd"           # "adam" | "sgd" (SGD con momentum=0.9)
TASA_APRENDIZAJE = 0.00954    # Ej: 0.0001, 0.001, 0.00954, 0.5
PENALIZACION_L2 = 1.72e-6     # Ej: 0.0, 1e-4, 0.05, 0.5
TAMANO_LOTE = 128             # Ej: 32, 128, 256, 2048
EPOCAS_MAX = 20               # En demo 20-30 es ideal (< 30 s)
PACIENCIA = 10                # Épocas sin mejora en validación para early stopping
SEMILLA = 2026

# Solo aplica cuando PARTE == "lgd" (en PD la pérdida siempre es BCE)
PERDIDA_LGD = "bce"           # "bce" (Fractional Logit) | "mse"
# =============================================================================


def _leer_por_conjunto(ruta_csv: Path) -> dict[str, dict[str, str]]:
    if not ruta_csv.exists():
        return {}
    with open(ruta_csv, encoding="utf-8", newline="") as f:
        return {fila["conjunto"]: fila for fila in csv.DictReader(f)}


def _imprimir_resumen(
    parte: str,
    ruta_vivo: Path,
    ruta_oficial: Path,
    usar_demo: bool,
) -> None:
    vivo = _leer_por_conjunto(ruta_vivo)
    oficial = _leer_por_conjunto(ruta_oficial)
    if not vivo:
        return

    print("\n" + "=" * 72)
    print(f"RESUMEN COMPARATIVO ({parte.upper()}) — CORRIDA EN VIVO vs. MODELO OFICIAL (30 semillas)")
    if usar_demo:
        print("(Nota: corrida en vivo usa modo DEMO; el modelo oficial usó 100 % de los datos)")
    print("-" * 72)

    if parte == "pd":
        metricas = [("auc", "AUC"), ("gini", "Gini"), ("ks", "KS"), ("brier", "Brier"), ("log_loss", "LogLoss")]
    else:
        metricas = [("rmse", "RMSE"), ("mae", "MAE")]

    for conj in ("entrenamiento", "validacion", "prueba"):
        if conj not in vivo:
            continue
        fv = vivo[conj]
        fo = oficial.get(conj)
        partes_vivo = [f"{etq}={float(fv[col]):.4f}" for col, etq in metricas]
        print(f"  [{conj.upper():<13}] EN VIVO : " + " | ".join(partes_vivo))
        if fo:
            partes_of = [
                f"{etq}={float(fo[f'{col}_mean']):.4f}±{float(fo[f'{col}_std']):.4f}"
                for col, etq in metricas
            ]
            partes_delta = [
                f"Δ{etq}={float(fv[col]) - float(fo[f'{col}_mean']):+.4f}"
                for col, etq in metricas
            ]
            print(f"  {'':<15} OFICIAL : " + " | ".join(partes_of))
            print(f"  {'':<15} DELTA   : " + " | ".join(partes_delta))

    f_ref = vivo.get("prueba") or next(iter(vivo.values()))
    print("-" * 72)
    print(
        f"  Parámetros: {int(float(f_ref['parametros'])):,}  |  "
        f"Mejor época: {int(float(f_ref['mejor_epoca']))}/{int(float(f_ref['epocas_corridas']))}  |  "
        f"Tiempo: {float(f_ref['segundos']):.2f} s"
    )
    print("=" * 72)


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    venv_py = raiz / ".venv" / "Scripts" / "python.exe"
    python_exe = str(venv_py) if venv_py.exists() else sys.executable

    if PARTE == "pd":
        carpeta = raiz / "parte_1"
        modulo = "src.red_neuronal"
        config = "configs/pd.yaml"
        prefijo = "red_neuronal"
        ruta_res = carpeta / "results" / "red_neuronal" / ("demo" if USAR_DEMO else "") / "entrenar"
        ruta_fig = carpeta / "figures" / ("demo" if USAR_DEMO else "") / "entrenar" / "historial_perdida.png"
        ruta_oficial = carpeta / "results" / "red_neuronal" / "resumen_semillas.csv"
    elif PARTE == "lgd":
        carpeta = raiz / "parte_2"
        modulo = "src.red_lgd"
        config = "configs/lgd.yaml"
        prefijo = "red"
        ruta_res = carpeta / "results" / "red" / ("demo" if USAR_DEMO else "") / "entrenar"
        ruta_fig = carpeta / "figures" / "red" / ("demo" if USAR_DEMO else "") / "entrenar" / "historial_perdida.png"
        ruta_oficial = carpeta / "results" / "red" / "resumen_semillas.csv"
    else:
        raise ValueError("PARTE debe ser 'pd' o 'lgd'.")

    sobrescrituras = [
        f"{prefijo}.entrenar.capas_ocultas={CAPAS_OCULTAS}",
        f"{prefijo}.entrenar.activacion={ACTIVACION}",
        f"{prefijo}.entrenar.dropout={DROPOUT}",
        f"{prefijo}.entrenar.optimizador={OPTIMIZADOR}",
        f"{prefijo}.entrenar.tasa_aprendizaje={TASA_APRENDIZAJE}",
        f"{prefijo}.entrenar.penalizacion_l2={PENALIZACION_L2}",
        f"{prefijo}.entrenar.tamano_lote={TAMANO_LOTE}",
        f"{prefijo}.entrenar.epocas_max={EPOCAS_MAX}",
        f"{prefijo}.entrenar.paciencia={PACIENCIA}",
        f"{prefijo}.entrenar.semilla={SEMILLA}",
        f"{prefijo}.demo.epocas_max={EPOCAS_MAX}",
        f"{prefijo}.demo.fraccion_entrenamiento={FRACCION_DEMO}",
    ]
    if PARTE == "lgd":
        sobrescrituras.append(f"{prefijo}.entrenar.perdida={PERDIDA_LGD}")

    cmd = [python_exe, "-m", modulo, "--config", config, "--modo", "entrenar"]
    if USAR_DEMO:
        cmd.append("--demo")
    for s in sobrescrituras:
        cmd.extend(["--set", s])

    print("=" * 72)
    print(f"PRUEBA EN VIVO -> PARTE={PARTE.upper()} | DEMO={USAR_DEMO}")
    print(f"Directorio: {carpeta}")
    print("Comando equivalente:")
    print(" ", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    print("=" * 72, flush=True)

    subprocess.run(cmd, cwd=carpeta, check=True)
    _imprimir_resumen(PARTE, ruta_res / "metricas_entrenar.csv", ruta_oficial, USAR_DEMO)
    print(f"Curva de pérdida actualizada en: {ruta_fig}")


if __name__ == "__main__":
    main()
