# Código y resultados del artículo

Experimentos del artículo sobre el efecto de la partición de los datos en la clasificación de estados de movimiento con sEMG en el exoesqueleto AgroArm-1. `codigo/` contiene los scripts y `resultados/` los resultados que aparecen en el artículo.

## Requisitos

Python 3.13 con las librerías y versiones de `codigo/VERSIONES.txt`. La semilla es 42 en todos los análisis.

## Reproducción

1. Crear una carpeta `data/` en la raíz del repositorio y copiar en ella, sin subcarpetas, los cinco `emg_*.csv` de `Datos 1.zip` y `Datos 2.zip`. `Datos 3.zip` no se usa en el artículo.
2. Desde la raíz, ejecutar `python procesamiento/01_extraer_features.py`. Genera un `featok_*.csv` por sesión en `resultados/`. Con otras versiones de las librerías, los valores pueden diferir de los usados en el artículo en menos de una parte en 10¹⁰.
3. Desde `repositorio_articulo/codigo/`, ejecutar los scripts de la tabla. `FEAT` es la carpeta con los `featok_*.csv` (`../../resultados`) y `EMG` la carpeta `../../data`.

| Experimento | Comando | Resultado |
|---|---|---|
| E0 | `python e0_replica_tabla421.py FEAT ../resultados/e0_tabla421.json` | `e0_tabla421.json` |
| E1 | `python e1_escalera.py FEAT ../resultados/e1_N1.json N1` (y `N0`, `N2`, `N3`, `N4`) | `e1_N*.json` |
| E2 | `python e2_fuga.py FEAT ../resultados/e2_N1.json N1` | `e2_N1.json` |
| E3 | `python e3_transferencia.py FEAT ../resultados/e3_N1.json N1` (y `N2`) | `e3_N*.json` |
| E4 | `python e4_construir_puerta.py EMG puerta.npz`, luego `e4_puerta.py`, `e4b_inicio.py` y `e4c_delta_auc.py` con `puerta.npz` | `e4.json`, `e4b.json`, `e4c.json` |
| E5b | `python e5b_sin_imu.py FEAT ../resultados/e5b.json` | `e5b.json` |
| E6 | `python e6_solapamiento_n_fijo.py FEAT ../resultados/e6.json` | `e6.json` |
| E7 | `python e7_simulacion.py ../resultados/e7.json` | `e7.json` |
| E8 | `python e8_seis_clases.py FEAT ../resultados/e8.json` | `e8.json` |
| E9 | `python e9_cnn_lstm.py FEAT ../resultados/e9.json CONFIG ESQUEMA`, con `CONFIG` = `C`, `A`, `B` y `ESQUEMA` = `aleatoria`, `bloque`, `sesion`, `carga`; semillas adicionales 43 a 46 como sexto argumento | `e9.json` |
| E10 | `python e10_replica_publica.py PUBLICO ../resultados/e10.json` (y `780.2` como tercer argumento para `e10_fs780.json`) | `e10.json`, `e10_fs780.json` |
| A1, A2, A4 | `python a1_replicas_bootstrap.py FEAT ../resultados/a1.json` (igual para `a2_confusion.py` y `a4_bloques_vecinos.py`) | `a1.json`, `a2.json`, `a4.json` |
| A3, A3b | `python -I a3_frecuencia_muestreo.py PUBLICO ../resultados/a3.json` (igual para `a3b_contraste_articulo.py`) | `a3.json`, `a3b.json` |
| Tablas | `python tablas.py ../resultados ../resultados/tablas.md` | `tablas.md` |
| Figuras | `python figuras.py FEAT ../resultados figuras` | carpeta `figuras/` |

`PUBLICO` es la carpeta donde se descomprime el conjunto público *EMG elbow dataset* (Toro-Ossaba y Tejada, Zenodo, DOI [10.5281/zenodo.7946782](https://doi.org/10.5281/zenodo.7946782), CC BY 4.0). Solo se usan sus registros de flexión y extensión.

`codigo/PLAN_DE_ANALISIS.md` es el plan de análisis escrito antes de ejecutar los experimentos, con su adenda y las desviaciones.
