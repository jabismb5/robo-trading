# Robô de Trading (somente simulação)

## Versão 2: robô principal "Tendência Lenta"
Decide uma vez por dia, às 21h de Brasília. Cada média (20, 50, 100 e 200 dias) abaixo do preço vale um voto a favor de estar
comprado. Com mercado agitado, investe menos. Regras fixadas em `robo/pesquisa.py` antes de ver o resultado; código em `robo/lento.py`.
**É candidato, não aprovado:** a aba Laboratório mostra o que ainda falta provar. Os três robôs antigos deram prejuízo e seguem só como comparação.

Três robôs com R$ 150 virtuais cada, operando Bitcoin e Ethereum com preços públicos da Binance.
**Não existe neste projeto nenhum código que envie ordens, deposite, saque ou use chave de corretora.**

## Instalar pelo celular
1. No GitHub, crie um repositório **público** chamado `robo-trading` (marque "Add a README file").
2. **Settings → Pages → Source: GitHub Actions**.
3. **Add file → Upload files**: envie `robo-trading.zip` e confirme em **Commit changes**.
4. **Add file → Create new file**: no nome, digite `.github/workflows/robo.yml`, cole o conteúdo do arquivo `robo.yml` e confirme.
5. **Actions → Robô → Run workflow → simular**. Depois repita escolhendo **laboratorio**.
6. O painel fica em `https://SEU-USUARIO.github.io/robo-trading/`. No navegador, use "Adicionar à tela inicial".

## O que cada parte faz
| Arquivo | Função |
|---|---|
| `config.toml` | Tudo que você pode ajustar: perfil de risco, custos, modo, parâmetros |
| `robo/dados.py` | Busca e confere os preços |
| `robo/estrategias.py` | Indicadores e regras dos robôs A, B e C |
| `robo/motor.py` | Carteira virtual e gestão de risco (igual no backtest e ao vivo) |
| `robo/vivo.py` | Rodada de hora em hora |
| `robo/laboratorio.py`, `binarias.py` | Backtest, walk-forward, sorteio, projeções e estudo de binárias |
| `docs/` | Painel do celular |
| `dados/` | Histórico: operações, sinais, patrimônio, laboratório |

## Regras que não mudam
- Só compra, sem alavancagem e sem martingale.
- O sinal sai no fechamento do candle, e a compra ocorre na abertura do seguinte.
- Se stop e alvo cabem no mesmo candle, conta como stop.
- Suspenso por queda máxima, o robô só volta com **Run workflow → retomar**. Leia o diário antes.
- O laboratório sugere, mas nunca altera a configuração sozinho.

## Limitações
- O GitHub pode atrasar ou pular horários. A rodada seguinte processa os candles perdidos em ordem, com o mesmo resultado.
  Por isso, isto mede a estratégia, não a velocidade de execução.
- O preço vem de candles: o livro de ofertas não é simulado. O custo de 0,25% por ordem (taxa + deslize) é uma hipótese.
- Não há leitura de notícias, ações, Forex nem inteligência artificial nesta versão.
- O período de teste só vale enquanto não for usado para escolher parâmetros. Mudar a configuração olhando para ele o invalida.
- O uso contínuo do Actions depende das regras do GitHub, que podem mudar.
- Resultado simulado não garante resultado real. Não é recomendação de investimento.

## No computador (opcional)
`pip install -r requirements.txt`, depois `python -m pytest -q`, `python -m robo simular` ou `python -m robo laboratorio`.
