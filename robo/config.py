import pathlib
import tomllib

RAIZ = pathlib.Path(__file__).resolve().parent.parent


def carregar(caminho=None):
    cfg = tomllib.loads((caminho or RAIZ / "config.toml").read_text(encoding="utf-8"))
    if cfg["modo"] not in ("simulador", "observador"):
        raise ValueError("config.toml: modo deve ser simulador ou observador")
    if cfg["perfil"] not in cfg["perfis"]:
        raise ValueError("config.toml: perfil desconhecido")
    if cfg["capital"] <= 0:
        raise ValueError("config.toml: capital deve ser maior que zero")
    for p in cfg["perfis"].values():
        if not (0 < p["risco"] <= 0.02 and 0 < p["exposicao"] <= 1):
            raise ValueError("config.toml: risco máximo é 0.02 e exposição máxima é 1 (sem alavancagem)")
    return cfg
