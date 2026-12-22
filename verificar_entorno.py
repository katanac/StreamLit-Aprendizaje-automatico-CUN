# Verifica que el entorno de cada integrante pueda cargar y usar los modelos.
# Uso (desde la carpeta del proyecto):  python verificar_entorno.py
import sys, json
from pathlib import Path
from importlib import metadata

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
errores = []

print("Python:", sys.version.split()[0])
req = RAIZ / "requirements.txt"
if req.exists():
    for linea in req.read_text(encoding="utf-8").splitlines():
        if "==" not in linea:
            continue
        nombre, version = linea.strip().split("==")
        try:
            instalada = metadata.version(nombre)
        except metadata.PackageNotFoundError:
            instalada = None
        if instalada != version:
            errores.append(f"{nombre}: requerida {version}, instalada {instalada}")
            print(f"  [X] {nombre}: requerida {version}, instalada {instalada}")
        else:
            print(f"  [OK] {nombre} {version}")
else:
    errores.append("Falta requirements.txt")

try:
    import joblib, pandas as pd, numpy as np
    from quantix_modelos import predecir_eventos
    bundle = joblib.load(RAIZ / "models" / "quantix_bundle.joblib")
    X = pd.read_csv(RAIZ / "outputs" / "ACA1_ejemplo_entrada.csv").drop(columns="event_id")
    sal = predecir_eventos(bundle, X)
    cols = [c for c in sal.columns if c.startswith("prob_")]
    assert len(sal) == len(X) and sal[cols].notna().all().all()
    assert ((sal[cols] >= 0) & (sal[cols] <= 1)).all().all()
    print(f"  [OK] Paquete cargado y {len(X)} filas predichas con {len(cols)} modelos")
    json.load(open(RAIZ / "models" / "ACA1_app_spec.json", encoding="utf-8"))
    print("  [OK] ACA1_app_spec.json legible")
except Exception as e:
    errores.append(f"{type(e).__name__}: {e}")
    print("  [X]", type(e).__name__, e)

print("\nRESULTADO:", "TODO CORRECTO" if not errores else "HAY PROBLEMAS -> " + "; ".join(errores))
sys.exit(1 if errores else 0)
