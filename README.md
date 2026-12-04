# Worker Runpod · DentalSegmentator (CBCT → dientes con raíz)

Hace lo mismo que el cuaderno de Colab (nnU-Net v2, mismos parámetros y mismas versiones:
torch 2.11.0 + cu128, nnunetv2 2.8.1), pero como worker serverless y entregando **solo lo que
se usa después**: lo que consume el kit corona-raíz y lo que necesita el visor de cortes.

| Archivo | Para qué | Tamaño (caso del cuaderno) |
|---|---|---|
| `labels.nii.gz` | mapa de etiquetas de nnU-Net → paso 5 (`--cbct-nifti --label 3\|4`) | 1-3 MB |
| `dientes_sup.stl` | etiqueta 3, mm en LPS → paso 4 (`--cbct`) de la arcada `mx` | ~11 MB (229 k caras) |
| `dientes_inf.stl` | etiqueta 4 → paso 4 de la arcada `md` | ~9 MB (174 k caras) |
| `volume.nii.gz` | visor: el CBCT en grises, **int16**, sobre la rejilla de `labels.nii.gz` y recortado a dientes + 25 mm (20 mm en vertical) | decenas de MB |
| `pano_mx.png` · `pano_md.png` | visor: panorámica ya calculada de cada arcada (bloque de 10 mm sobre la curva) | ~100-300 KB |
| `teeth.nii.gz` | dientes **uno a uno**: mapa de etiquetas en la misma rejilla que `labels.nii.gz`; cada vóxel lleva el número FDI de su diente | 1-3 MB |
| `cbct.json` | metadatos, control de calidad y `viewer` (curvas panorámicas, ventana de grises, geometría); se sube **el último** | KB |

No se generan ni se suben maxilar (1,29 M caras, ~65 MB), mandíbula (~37 MB) ni canal. No se
pierden: están dentro de `labels.nii.gz` (etiquetas 1, 2 y 5) y se pueden mallar más adelante sin GPU.

## Contrato

```jsonc
// job["input"]
{
  "cbct_url":   "https://API/api/runpod-cbct/<token>/cbct.zip",   // .zip (carpeta DICOM) · .dcm · .nii · .nii.gz
  "result_url": "https://API/api/runpod-cbct-result/<token>",     // el worker hace PUT a <result_url>/<nombre>
  "name": "caso", "use_mirroring": true,                           // opcionales
  "per_tooth": true                                                // opcional; false = sin teeth.nii.gz
}
// job["output"] (JSON pequeño; los archivos ya están en la API)
{
  "uploaded": true,
  "files":  { "labels.nii.gz": {"bytes": 0, "sha256": ""}, "dientes_sup.stl": {}, "dientes_inf.stl": {} },
  "volume": { "original": {"size": [], "spacing": []}, "size": [], "spacing": [], "resampled": true },
  "voxels": { "0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0 },
  "meshes": { "dientes_sup": {"faces": 0, "volume_mm3": 0, "bounds_mm": [], "pieces": 1, "largest_piece_pct": 100} },
  "viewer": {
    "volume": { "file": "volume.nii.gz", "dtype": "int16", "size": [], "spacing": [], "origin": [], "direction": [],
                "offset_ijk": [], "window": {"low": 0, "high": 0} },
    "curves": { "md": { "points_mm": [[0, 0]], "step_mm": 1, "length_mm": 0, "teeth_z_mm": [0, 0], "fit_mm": 0 } },
    "panos":  { "md": { "file": "pano_md.png", "ds_mm": 0.3, "dz_mm": 0.3, "z_top_mm": 0, "width": 0, "height": 0 } } },
  "teeth": {                                                       // null si no se pidió o si falló
    "file": "teeth.nii.gz", "dtype": "uint8", "fdi": [11, 12, 13], "agreement_pct": 96.4,
    "structures": { "11": { "name": "upper_right_central_incisor_fdi11", "voxels": 0, "volume_mm3": 0,
                            "centroid_mm": [0, 0, 0], "bounds_mm": [[0, 0, 0], [0, 0, 0]] } } },
  "empty": [], "warnings": [], "model": {}, "timings_ms": {}
}
```
Los errores previstos (URL caducada, zip sin DICOM, volumen sin dientes, la API rechaza la subida)
vuelven como `{"error": "mensaje"}`: Runpod marca el job FAILED y el mensaje llega limpio a
`SegmentationJob.error`. Mientras trabaja, `/status` muestra el paso en `output`
(`download · load · segment · mesh · upload`).

Si una arcada no entra en el CBCT, su STL no se sube y aparece en `empty`. `pieces` /
`largest_piece_pct` avisan cuando la arcada sale partida en trozos: `cargar_stl_cerrado()` del kit se
queda solo con el trozo mayor, así que en el paso 5 conviene `--cbct-nifti labels.nii.gz`, no el STL.

## Dientes uno a uno

`labels.nii.gz` separa los dientes por arcada (etiquetas 3 y 4), no pieza por pieza. Para eso corre un
segundo modelo sobre el mismo volumen, la tarea `teeth` de TotalSegmentator (entrenada con ToothFairy3,
de uso libre, Apache-2.0), y se entrega `teeth.nii.gz`, en la **misma rejilla** que `labels.nii.gz`:

| Código | Qué es |
|---|---|
| 11-48 | cada diente, por su número FDI |
| 111-148 | la pulpa de ese diente (FDI + 100) |
| 1 · 2 | mandíbula · maxilar |
| 3 · 4 | canal dentario inferior izquierdo · derecho |
| 5 · 6 | seno maxilar izquierdo · derecho |
| 7 | faringe |
| 8 · 9 · 10 | puente · corona · implante |
| 103 · 104 · 105 | canal incisivo izquierdo · derecho · canal lingual |

El código es el número que ya trae el nombre de cada clase del modelo (`..._fdi21` → 21), no su índice
interno: no cambia aunque el modelo se reentrene con otra lista. `cbct.json.teeth.structures` dice qué
hay en cada caso, con su volumen, su centro y su caja en mm (LPS). Quitar un diente en el visor es
ocultar los vóxeles con su código (y los de su pulpa).

`agreement_pct` es cuánto de lo que este modelo llama diente lo es también para `labels.nii.gz`. Por
debajo del 70 % sale un aviso: los dos modelos no están viendo los mismos dientes y la numeración no
es de fiar. Un diente ausente simplemente no aparece en `fdi`.

Es un extra: si este modelo falla, el job termina igual con todo lo demás, `teeth` queda en `null`,
hay un aviso y se pide worker nuevo. `"per_tooth": false` en la entrada (o `DENTALSEG_TEETH=0` en el
endpoint) lo salta. La API tiene que aceptar la subida de `teeth.nii.gz`.

Dos detalles de cómo corre aquí: predice en el propio proceso (misma razón que DentalSegmentator: sin
`/dev/shm`) y sus pesos van en la misma carpeta que los de DentalSegmentator, porque nnU-Net lee esa
ruta una sola vez. El envío de estadísticas de uso de TotalSegmentator queda apagado en la imagen.

## Curva panorámica automática

Sale de la propia segmentación, sin que nadie la dibuje: los dientes de la arcada se proyectan sobre
el plano axial y, visto desde el extremo abierto de la U, se reparten en sectores angulares; de cada
sector se toma el radio mediano (el centro de la banda de dientes) y por esos puntos pasa un spline
suavizado, que salva los huecos de dientes ausentes. Se alarga 12 mm por cada extremo y va de la
derecha del paciente a la izquierda (convención radiológica), un punto por mm, en mm LPS.
`fit_mm` es la distancia mediana de los dientes a la curva (normal: 1-2,5 mm). Si no se puede trazar
(muy pocos dientes, campo parcial) no hay curva ni panorámica de esa arcada y queda un aviso: el
front tendrá que dejar dibujarla a mano. Supone, como el kit, que el volumen está en LPS.

## Probar sin GPU

```
pip install numpy scipy scikit-image trimesh SimpleITK requests runpod
python test_local.py
```
Sustituye la red por un umbral sobre CBCT sintéticos y comprueba el resto: zip DICOM / NIfTI,
remuestreo, mallas en mm del paciente (también con la matriz de dirección girada), superficie
cerrada, volumen del visor casado vóxel a vóxel con las etiquetas (con y sin recorte), curva
panorámica a menos de 1 mm del centro real de la arcada con tres orientaciones del archivo,
panorámica, dientes uno a uno (también el modelo se sustituye: se comprueban los códigos FDI, la
rejilla, `per_tooth=false` y que un fallo suyo no tumba el job), subida por PUT, errores y limpieza
de temporales.

## Construir y desplegar

```
docker build --platform linux/amd64 -t USUARIO/dentalseg-worker:1.0 .
docker push USUARIO/dentalseg-worker:1.0
```
El build descarga los pesos de Zenodo (~230 MB, con md5) y los de la tarea `teeth` de TotalSegmentator
(tres modelos, desde sus releases de GitHub), y termina con una prueba de humo que carga el modelo en
CPU y comprueba que los de `teeth` están en su sitio: si nnunetv2, torch y los pesos no encajan, falla
ahí y no en el primer job.

`torchvision` se instala a la vez que `torch` y del mismo índice (`cu128`; 2.11.0 ↔ 0.26.0). No está
en `requirements.txt`, pero llega por `nnunetv2 → dynamic-network-architectures → timm`, y si pip lo
trae de PyPI viene compilado para otra versión de CUDA: los dientes uno a uno fallan con
`operator torchvision::nms does not exist` y el resto del job sale bien. El build lo comprueba justo
después de instalar las dependencias. Al subir de versión de torch, sube también `TORCHVISION_VERSION`.
También puedes conectar el repo de GitHub al endpoint y dejar que Runpod construya la imagen.

Endpoint (Serverless → New Endpoint → imagen Docker), tipo cola (queue-based):
- GPU de 16-24 GB (en Colab bastó una T4 de 16 GB). Si el volumen no cabe en VRAM, nnU-Net pasa
  los resultados a CPU por su cuenta: más lento, pero no falla.
- Container disk ≥ 15 GB (un CBCT descomprimido ronda 1 GB de temporales por job).
- Versiones de CUDA permitidas: 12.8 o superior (las ruedas de torch son cu128).
- Execution timeout ≥ 20 min (el cliente ya lo pide por job con `policy.executionTimeout`).
- En `.env` de la API: `RUNPOD_CBCT_ENDPOINT=<id del endpoint>`.

Prueba en una máquina con GPU (o un Pod): edita `test_input.json` con una URL pública de un CBCT y
ejecuta `python handler.py`. Sin `result_url` no sube nada: devuelve las métricas y el mapa de
etiquetas en base64.

## Variables de entorno (opcionales)

`DENTALSEG_MODEL_ROOT` (`/models/nnunet/results`) · `DENTALSEG_PRELOAD` (`1`: carga el modelo al
arrancar) · `DENTALSEG_MAX_DOWNLOAD_MB` (`3000`) · `DENTALSEG_MAX_UNZIPPED_MB` (`8000`) ·
`DENTALSEG_WORK_ROOT` (`/tmp/dentalseg`) · `DENTALSEG_TEETH` (`1`; `0` = sin dientes uno a uno) ·
`DENTALSEG_DATASET` (`DentalSegmentator`: parte del nombre de la carpeta de su modelo) ·
`DENTALSEG_TEETH_DEVICE` (`gpu`; `cpu` o `mps` sólo para pruebas fuera de Runpod).

## Diferencias con el cuaderno (ninguna cambia la segmentación)

- `predict_from_files_sequential` en vez de `predict_from_files`: mismo resultado, sin procesos
  hijo (en un contenedor serverless `/dev/shm` suele ser de 64 MB y el paso de tensores entre
  procesos revienta).
- Solo se mallan las etiquetas 3 y 4, sobre el recorte de la etiqueta y con un vóxel de margen: la
  superficie queda cerrada aunque el diente toque el borde del volumen.
- Las caras se orientan hacia fuera (en el cuaderno quedaban hacia dentro por el cambio de orden de
  ejes; el kit ya lo corregía con `fix_normals()`).
- Además de lo del cuaderno: volumen para el visor, curva panorámica y panorámica (unos segundos
  de CPU; no tocan la GPU).

- Además de lo del cuaderno: los dientes uno a uno (un segundo modelo; añade su tiempo de GPU al job).

Pesos: Zenodo 10.5281/zenodo.10829675 (CC BY 4.0) · TotalSegmentator, tarea `teeth` (Apache 2.0; datos
ToothFairy3, citar Bolelli et al., CVPR 2025). Código: nnU-Net, MIC-DKFZ (Apache 2.0).
Herramienta de investigación, no dispositivo médico.
