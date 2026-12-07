## Estrutura do Repositório

- `guia.ipynb`: notebook principal em **NumPy puro** (e `matplotlib` para gráficos) validando todas as questões do projeto com semente determinística (`np.random.seed(42)`).
- `outputs/`: figuras geradas pelo notebook e utilizadas no relatório técnico em PDF.
- `pyproject.toml`, `uv.lock`, `.python-version`: especificação reprodutível do ambiente Python via `uv`.

## Reprodutibilidade com `uv`

1. Instale o [`uv`](https://docs.astral.sh/uv/) (caso ainda não tenha).
2. Na raiz do repositório, sincronize o ambiente exato travado em `uv.lock`:
   ```bash
   uv sync
   ```
3. Rode o notebook de solução
    ```bash
    uv run jupyter nbconvert --to notebook --execute --inplace guia.ipynb
    ```