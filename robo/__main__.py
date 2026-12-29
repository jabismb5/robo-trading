import os
import sys

from . import armazenamento as arq, laboratorio, painel, vivo
from .config import carregar


def main():
    acao = sys.argv[1] if len(sys.argv) > 1 else "simular"
    cfg = carregar()
    salvar = True
    if acao == "simular":
        salvar, avisos = vivo.rodada(cfg)
        print("Rodada concluída.", "Avisos: " + "; ".join(avisos) if avisos else "Sem avisos.")
    elif acao == "laboratorio":
        laboratorio.executar(cfg)
    elif acao == "retomar":
        estado = arq.ler_json("estado.json") or sys.exit("Ainda não há estado para retomar.")
        for e in [*estado["robos"].values(), estado.get("lento", {"suspenso": False})]:
            if e["suspenso"]:
                e.update(suspenso=False, pico=e["patrimonio"])  # o histórico de perdas continua gravado
        arq.gravar_json("estado.json", estado)
    else:
        sys.exit("Use: python -m robo simular | laboratorio | retomar")
    painel.gerar(cfg)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"salvar={'sim' if salvar else 'nao'}\n")


main()
