"""Junta tudo em docs/dados.json, que o painel do celular lê."""
import json

from . import armazenamento as arq, estatistica as est, estrategias
from .config import RAIZ


def gerar(cfg, destino=None, demo=False):
    estado = arq.ler_json("estado.json") or {}
    ops = arq.ler_csv("operacoes.csv")
    pat = arq.ler_csv("patrimonio.csv")
    sinais = arq.ler_csv("sinais.csv")
    agora = estado.get("ultima_rodada", 0)
    ids = list(cfg["robos"])
    robos = []
    for r in ids:
        e = estado.get("robos", {}).get(r, {})
        meus = [t for t in ops if t["robo"] == r]
        situ = ("SUSPENSO" if e.get("suspenso") else "em pausa" if e.get("pausa_ate", 0) > agora else
                "comprado" if e.get("pos") else "aguardando")
        robos.append({"id": r, "nome": cfg["robos"][r]["nome"], "intervalo": cfg["robos"][r]["intervalo"],
                      "patrimonio": e.get("patrimonio", cfg["capital"]), "queda": e.get("dd_max", 0), "situacao": situ,
                      "resumo": est.resumo(meus), "bloqueios": e.get("bloqueios", {}),
                      "versao": estrategias.versao(r, cfg["robos"][r]["parametros"]),
                      "posicoes": [{"ativo": a, "entrada": p["entrada"], "stop": p["stop"], "alvo": p["alvo"],
                                    "preco": e["preco"].get(a), "ts": p["ts"], "motivo": p["motivo"],
                                    "valor": p["qtd"] * e["preco"].get(a, p["entrada"])}
                                   for a, p in e.get("pos", {}).items()]})
    periodos = {}
    for nome, d in (("dia", 1), ("semana", 7), ("mes", 30)):
        corte = agora - d * est.DIA
        sel = [t for t in ops if int(t["saida_ts"]) >= corte]
        ini = next((l for l in pat if int(l["ts"]) >= corte), None)
        por = {r: sum(float(t["resultado"]) for t in sel if t["robo"] == r) for r in ids}
        com = [r for r in ids if any(t["robo"] == r for t in sel)]
        erros = {}
        for t in sel:
            if t["observacao"]:
                erros[t["observacao"]] = erros.get(t["observacao"], 0) + 1
        periodos[nome] = {"resumo": est.resumo(sel),
                          "variacao": (sum(float(pat[-1][r]) - float(ini[r]) for r in ids) if ini and pat else 0),
                          "melhor": max(com, key=por.get) if len(com) > 1 else None,
                          "pior": min(com, key=por.get) if len(com) > 1 else None, "erros": erros}
    pl = arq.ler_csv("patrimonio_lento.csv")
    pp = max(1, len(pl) // 400)
    principal = {"nome": cfg["lento"]["nome"], "estado": estado.get("lento"), "medias": cfg["lento"]["medias"],
                 "ordens": arq.ler_csv("ordens_lento.csv")[-60:][::-1],
                 "curva": [{k: float(v) for k, v in l.items()} for l in pl[::pp] + (pl[-1:] if pl and (len(pl) - 1) % pp else [])]}
    passo = max(1, len(pat) // 400)
    curva = [{k: float(v) for k, v in l.items()} for l in pat[::passo] + (pat[-1:] if pat and (len(pat) - 1) % passo else [])]
    out = {"demo": demo, "modo": cfg["modo"], "perfil": cfg["perfil"], "capital": cfg["capital"], "agora": agora,
           "inicio": estado.get("inicio", 0), "avisos": estado.get("avisos", []), "mercado": estado.get("mercado", {}),
           "robos": robos, "principal": principal, "curva": curva,
           "operacoes": ops[-100:][::-1], "sinais": sinais[-30:][::-1], "periodos": periodos,
           "laboratorio": arq.ler_json("laboratorio.json")}
    arq.gravar_json("dados.json", out, destino or RAIZ / "docs")
