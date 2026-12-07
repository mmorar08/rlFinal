# Práctica 3 (final) · Grupo 2 · Marcos Morán y Alejandro Camahort

| Carpeta / fichero | Contenido |
|---|---|
| `codigo/` | Código: `env.py` (sin modificar), `caracteristicas.py` (estado x(s)), `recompensa.py` (una recompensa por entorno), `dqn.py` (DQN propio), `entrenamiento.py`, `evaluacion.py`, `main.py`, `grabar_videos.py`. `logs/`: salida de los entrenamientos, también de los que no funcionaron. |
| `pesos/` | Los 3 agentes finales, uno por entorno: `G2_entorno1.npz`, `G2_entorno2.npz`, `G2_entorno3.npz`. |
| `G2_presentacion.pptx` | Presentación. Los vídeos (GIF) de la diapositiva 12 se reproducen al presentar. |
| `G2_cuaderno_laboratorio.pdf` | Cuaderno de laboratorio de las sesiones 1 y 2. |
| `videos/` | Los mismos vídeos que la presentación, por separado. |

## Ejecutar

Python 3.12, torch 2.2.2, numpy < 2, gymnasium 1.0.0 (fijado en `pyproject.toml` / `uv.lock`).

```bash
cd codigo
uv sync
uv run python main.py --entorno 1 --carga ../pesos/G2_entorno1.npz   # evaluar (100 posiciones, greedy)
uv run python main.py --entorno 3 --pasos 500000 --guarda e3.pt       # entrenar
```

Resultados de evaluación (greedy): 100 posiciones → 99 % / 99 % / 97 % de éxito; 1000 posiciones → 97,8 % /
99,1 % / 98,8 %, sin choques salvo un 0,1 % en el entorno 3.
