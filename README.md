# PaperBot

Monitor pessoal de artigos científicos que coleta diariamente novos papers (começando pelo **arXiv**), filtra e pontua a relevância de acordo com o seu perfil em linguagem natural, gera resumos em **português (PT-BR)** via LLM e envia as recomendações com links para o artigo completo pelo **WhatsApp** ou **Telegram**.

---

## Visão Geral e Arquitetura Plugável

O pipeline diário segue 8 etapas com isolamento de falhas por categoria/fonte e por paper:

1. **Coleta (`Source`)**: busca papers recentes nas categorias configuradas (padrão: `cs.LG`, `cs.AI`, `cs.CL`, `stat.ML`), respeitando o intervalo mínimo de `3.0` segundos exigido pelo arXiv.
2. **Deduplicação (`Storage`)**: normaliza o ID canônico do arXiv (removendo URL, `.pdf` e sufixo `vN`), remove duplicatas do lote e ignora papers já registrados em SQLite (`data/paperbot.db`).
3. **Pré-filtro (`filter`)**: descarta papers com palavras em `exclude_keywords` e, se `include_keywords` estiver preenchido, mantém apenas os que combinam com pelo menos um termo.
4. **Pontuação e Ranqueamento (`LLMClient`)**: avalia título e abstract frente ao arquivo `interests.md` com nota de `0` a `10` e justificativa curta; mantém `score >= min_score`, ordena do maior para o menor e limita a `max_per_day`.
5. **Resumo em PT-BR (`LLMClient`)**: gera um resumo de 3 a 4 linhas cobrindo **qual problema**, **qual abordagem** e **qual resultado principal**.
6. **Formatação e Quebra em Blocos (`formatting`)**: monta a mensagem no modo `digest` (resumo único diário) ou `per_paper` (uma mensagem por artigo), com autores abreviados (`A. Silva et al.`), nota, justificativa, resumo e links `abs` e `pdf`, respeitando o limite de caracteres do provedor sem quebrar URLs.
7. **Notificação (`Notifier`)**: envia as mensagens pelo provedor configurado (ou apenas imprime no terminal em modo `--dry-run`).
8. **Persistência (`Storage`)**: grava os IDs processados no SQLite (`data/paperbot.db`) para nunca enviar o mesmo paper duas vezes.

### Interfaces Plugáveis

Todas as integrações implementam classes abstratas em `src/paperbot/`:

- **`Source`** (`src/paperbot/sources/base.py`): `fetch(categories: list[str], max_results: int) -> list[Paper]`. Hoje implementa `arXiv`, preparada para receber novas fontes como Semantic Scholar, Papers with Code e Hugging Face Daily Papers.
- **`LLMClient`** (`src/paperbot/llm/base.py`): `complete(prompt: str, system: str | None = None, temperature: float = 0.2) -> str`. Suporta `gemini`, `openai`, `anthropic` e servidores locais compatíveis com OpenAI (`openai_compat`).
- **`Notifier`** (`src/paperbot/notifiers/base.py`): atributos `name`, `max_chars` e método `send(messages: list[str]) -> None`. Suporta `callmebot`, `evolution_api`, `whatsapp_cloud_api` e `telegram`.

---

## Início Rápido (Quickstart)

### 1. Pré-requisitos e instalação

Requer **Python 3.11+**. Recomendamos usar o [`uv`](https://docs.astral.sh/uv/), mas `pip` também funciona normalmente.

#### Com `uv` (recomendado)

```bash
git clone <url-do-seu-repositorio>
cd scrapper-arxiv
uv sync --extra dev
```

#### Com `pip`

```bash
git clone <url-do-seu-repositorio>
cd scrapper-arxiv
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### 2. Configurar variáveis de ambiente (`.env`)

Copie o arquivo de exemplo e preencha **apenas** as chaves do LLM e do notificador que você vai utilizar:

```bash
# Linux / macOS
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

> **Importante:** o arquivo `.env` está no `.gitignore` e nunca deve ser versionado.

### 3. Editar seu perfil de interesses (`interests.md`)

Abra [`interests.md`](interests.md) e descreva em linguagem natural o que você quer priorizar (notas altas) e o que deseja evitar (notas baixas). O LLM usa esse texto diretamente ao pontuar cada artigo.

### 4. Ajustar `config.yaml`

Revise [`config.yaml`](config.yaml) para escolher categorias, limites diários, LLM e canal de entrega:

```yaml
sources:
  arxiv:
    enabled: true
    categories:
      - cs.LG
      - cs.AI
      - cs.CL
      - stat.ML
    max_results_per_category: 25
    request_interval_seconds: 3.0

interests_file: interests.md

filter:
  include_keywords: []
  exclude_keywords: []
  min_score: 7
  max_per_day: 5
  batch_size: 20

llm:
  provider: gemini
  model: gemini-flash-lite-latest
  temperature: 0.2
  request_interval_seconds: 13.0
  # base_url: http://localhost:11434/v1

notifier:
  provider: telegram    # telegram | callmebot | evolution_api | whatsapp_cloud_api
  mode: digest          # digest | per_paper

storage:
  db_path: data/paperbot.db
```

### 5. Testar com segurança (`--dry-run`)

Antes de enviar mensagens reais ou gravar estado no banco SQLite, execute em modo `--dry-run`:

```bash
uv run paperbot --config config.yaml --dry-run
# ou:
uv run python -m paperbot --config config.yaml --dry-run
```

No modo `--dry-run`, o PaperBot executa coleta, deduplicação, filtros, pontuação e resumo, imprime as mensagens formatadas no terminal (`stdout`), **pula** o envio pelo notificador e **não** grava os artigos como processados em `data/paperbot.db`.

Quando estiver satisfeito com a saída, rode o envio real:

```bash
uv run paperbot --config config.yaml
```

---

## Configuração de LLM

Escolha o provedor em `llm.provider` no `config.yaml` e informe a chave correspondente no `.env`.

### Google Gemini (padrão)

Configuração padrão no `config.yaml`:

```yaml
llm:
  provider: gemini
  model: gemini-flash-lite-latest
  temperature: 0.2
```

Como obter a `GEMINI_API_KEY`:
1. Acesse o [Google AI Studio](https://aistudio.google.com/).
2. Faça login com sua conta Google e clique em **Get API key** -> **Create API key**.
3. Copie a chave gerada e adicione ao `.env`:
   ```env
   GEMINI_API_KEY=sua-chave-aqui
   ```

### OpenAI

No `config.yaml`:

```yaml
llm:
  provider: openai
  model: gpt-4o-mini
  temperature: 0.2
```

No `.env`:

```env
OPENAI_API_KEY=sk-...
```

### Anthropic (Claude)

No `config.yaml`:

```yaml
llm:
  provider: anthropic
  model: claude-3-5-haiku-latest
  temperature: 0.2
```

No `.env`:

```env
ANTHROPIC_API_KEY=sk-ant-...
```

### LLM Local (Ollama, LM Studio, vLLM via API compatível com OpenAI)

Para rodar 100% localmente sem custo de API, utilize `provider: openai_compat` (ou `openai`) apontando `base_url` para o endpoint OpenAI-compatible local. Exemplo com **Ollama** e **Qwen**:

1. Instale o [Ollama](https://ollama.com/) e baixe um modelo:
   ```bash
   ollama pull qwen2.5:7b
   ```
2. Configure o `config.yaml`:
   ```yaml
   llm:
     provider: openai_compat
     model: qwen2.5:7b
     temperature: 0.2
     base_url: http://localhost:11434/v1
   ```
3. No `.env`, defina um valor simbólico caso o servidor local não exija autenticação:
   ```env
   OPENAI_API_KEY=ollama
   ```

---

## Configuração dos Provedores de WhatsApp e Telegram

Defina o provedor desejado em `notifier.provider` no `config.yaml` e preencha as credenciais no `.env`.

| Provedor (`notifier.provider`) | Limite por mensagem (`max_chars`) | Uso principal |
|---|---|---|
| `telegram` | `4096` | Alternativa gratuita, oficial e sem restrições de template (padrão recomendado) |
| `callmebot` | `1500` | WhatsApp pessoal rápido e gratuito (sujeito a lotação do bot) |
| `evolution_api` | `4096` | WhatsApp próprio auto-hospedado via Docker |
| `whatsapp_cloud_api` | `4096` | API oficial da Meta (WhatsApp Business) |

---

### 1. CallMeBot

Ideal para uso pessoal sem precisar subir servidor próprio, **quando houver vagas disponíveis** (o bot público do CallMeBot costuma atingir o limite de usuários e pausar novos cadastros temporariamente).

1. Adicione o número oficial do bot do CallMeBot para WhatsApp aos contatos do seu celular: **`+34 644 71 98 38`** (confirme em [callmebot.com](https://www.callmebot.com/blog/free-api-whatsapp-messages/) caso o número seja atualizado).
2. Pelo WhatsApp, envie a mensagem exata para esse contato:
   ```text
   I allow callmebot to send me messages
   ```
3. O bot responderá automaticamente com a sua **`apikey`** pessoal.
4. Preencha no `.env`:
   ```env
   CALLMEBOT_PHONE=+5511999999999
   CALLMEBOT_APIKEY=sua-apikey-recebida
   ```
5. No `config.yaml`, mantenha:
   ```yaml
   notifier:
     provider: callmebot
     mode: digest
   ```

> **Observação:** o CallMeBot impõe limite de `1500` caracteres por requisição. O PaperBot divide automaticamente o digest em múltiplas mensagens menores sem cortar links.

---

### 2. Evolution API (Docker + QR Code)

Indicada se você prefere enviar mensagens pelo seu próprio número/servidor sem limite rígido de 1500 caracteres.

1. Suba a Evolution API via Docker (exemplo mínimo com `docker-compose.yml`):
   ```yaml
   services:
     evolution-api:
       image: atendai/evolution-api:latest
       restart: unless-stopped
       ports:
         - "8080:8080"
       environment:
         AUTHENTICATION_API_KEY: "troque-por-uma-chave-forte"
   ```
   Ou com `docker run`:
   ```bash
   docker run -d --name evolution-api -p 8080:8080 \
     -e AUTHENTICATION_API_KEY="troque-por-uma-chave-forte" \
     atendai/evolution-api:latest
   ```
2. Crie uma instância (por exemplo, `paperbot`) via painel Manager da Evolution API ou requisição `POST /instance/create` enviando o header `apikey`.
3. Gere o **QR Code** da instância (`GET /instance/connect/paperbot` ou pelo painel) e escaneie no WhatsApp do seu celular em **Aparelhos conectados**.
4. Preencha no `.env` (sem `+` no número de destino, apenas DDI + DDD + número):
   ```env
   EVOLUTION_BASE_URL=https://seu-servidor-evolution.exemplo.com
   EVOLUTION_APIKEY=troque-por-uma-chave-forte
   EVOLUTION_INSTANCE=paperbot
   EVOLUTION_TO=5511999999999
   ```
5. No `config.yaml`:
   ```yaml
   notifier:
     provider: evolution_api
     mode: digest
   ```

---

### 3. WhatsApp Cloud API (Meta Oficial)

Indicada para integração oficial via Meta Business Platform.

1. Acesse o [Meta for Developers](https://developers.facebook.com/), crie um aplicativo do tipo **Business** e adicione o produto **WhatsApp**.
2. Em **WhatsApp -> Configuração da API**, anote o **Phone Number ID** (`WHATSAPP_CLOUD_PHONE_NUMBER_ID`).
3. Gere um **Token Permanente** (recomendado em produção, pois o token da tela inicial expira em 24h):
   - No [Meta Business Suite / Gerenciador de Negócios](https://business.facebook.com/settings/), vá em **Usuários -> Usuários do sistema**.
   - Crie um usuário do sistema, atribua a ele seu App e sua conta do WhatsApp Business.
   - Gere um token permanente com as permissões `whatsapp_business_messaging` e `whatsapp_business_management`. Esse será o `WHATSAPP_CLOUD_TOKEN`.
4. Crie e aprove um **Modelo de Mensagem (Template)**:
   - A Meta exige um template aprovado para mensagens ativas enviadas fora da janela de atendimento de 24h.
   - Em **Gerenciador do WhatsApp -> Modelos de mensagem**, crie um template (ex.: categoria **Utilidade / Utility**, idioma `pt_BR`) contendo um campo variável no corpo (ex.: `{{1}}`) para receber o conteúdo enviado pelo PaperBot, e aguarde a aprovação.
5. Preencha no `.env`:
   ```env
   WHATSAPP_CLOUD_TOKEN=seu-token-permanente-meta
   WHATSAPP_CLOUD_PHONE_NUMBER_ID=123456789012345
   WHATSAPP_CLOUD_TO=5511999999999
   WHATSAPP_CLOUD_TEMPLATE=nome_do_template_aprovado
   ```
   *(Deixe `WHATSAPP_CLOUD_TEMPLATE` vazio apenas para testes em modo texto livre dentro de uma janela de 24h aberta com o número de destino.)*
6. No `config.yaml`:
   ```yaml
   notifier:
     provider: whatsapp_cloud_api
     mode: digest
   ```

---

### 4. Telegram (padrão recomendado)

Alternativa gratuita, oficial, estável e sem necessidade de QR Code, vagas ou aprovação de templates.

1. No Telegram, abra uma conversa com [`@BotFather`](https://t.me/BotFather) e envie `/newbot`.
2. Escolha um nome e um username terminado em `bot` para receber o **`TELEGRAM_BOT_TOKEN`**.
3. Abra uma conversa com o seu novo bot e envie `/start`.
4. Descubra o seu **`TELEGRAM_CHAT_ID`** acessando no navegador (substituindo `<SEU_TOKEN>`):
   ```text
   https://api.telegram.org/bot<SEU_TOKEN>/getUpdates
   ```
   Localize o campo `"chat": {"id": 123456789}` na resposta JSON (ou consulte o `@userinfobot`).
5. Preencha no `.env`:
   ```env
   TELEGRAM_BOT_TOKEN=123456789:ABCdef...
   TELEGRAM_CHAT_ID=123456789
   ```
6. No `config.yaml`:
   ```yaml
   notifier:
     provider: telegram
     mode: digest
   ```

---

## Agendamento Diário

### Opção 1: GitHub Actions (na nuvem, gratuito)

O workflow [`.github/workflows/daily.yml`](.github/workflows/daily.yml) já está configurado para rodar diariamente às **11:00 UTC (08:00 BRT)** e também manualmente pela aba **Actions** (`workflow_dispatch`).

Passo a passo para ativar no seu repositório GitHub:

1. **Adicione os Secrets**: vá em **Settings -> Secrets and variables -> Actions -> New repository secret** e cadastre as variáveis necessárias para o LLM e notificador que você escolheu (mesmos nomes do `.env.example`, por exemplo `GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`).
2. **Habilite permissão de escrita**: vá em **Settings -> Actions -> General**, role até **Workflow permissions** e selecione **Read and write permissions** (o workflow também declara `permissions: contents: write`).
3. **Persistência automática do banco SQLite**: ao final de cada execução, se houver novos artigos processados, o workflow faz `git add data/paperbot.db`, cria um commit automático como `github-actions[bot]` e envia o `push` para o repositório, preservando o histórico de deduplicação entre execuções.

> **Dica:** para testar imediatamente no GitHub após configurar os Secrets, abra a aba **Actions -> PaperBot Daily -> Run workflow**.

### Opção 2: Execução Local ou em VPS

#### Linux / macOS (`crontab -e`)

Edite o cron do usuário (`crontab -e`) para rodar todo dia às 08:00:

```cron
0 8 * * * cd /caminho/absoluto/para/scrapper-arxiv && /caminho/absoluto/para/scrapper-arxiv/.venv/bin/paperbot --config config.yaml >> /caminho/absoluto/para/scrapper-arxiv/paperbot.log 2>&1
```

*(Se preferir usar `uv`, garanta que o diretório onde o `uv` está instalado conste no `PATH` do cron e execute `uv run paperbot --config config.yaml`.)*

#### Windows (Agendador de Tarefas / Task Scheduler)

1. Abra o **Agendador de Tarefas** (`taskschd.msc`) e clique em **Criar Tarefa Básica**.
2. Defina o disparador como **Diariamente** no horário desejado (ex.: `08:00`).
3. Em **Ação -> Iniciar um programa**:
   - **Programa/script**: caminho completo para `.venv\Scripts\paperbot.exe` (ou `uv.exe`).
   - **Adicione argumentos**: `--config config.yaml` (ou `run paperbot --config config.yaml` se usar `uv.exe`).
   - **Iniciar em (opcional, recomendado)**: caminho da pasta do projeto (ex.: `E:\Faculdade\Projetos\scrapper-arxiv`).

---

## Executando os Testes

Para rodar toda a suíte de testes automatizados:

```bash
uv run pytest
```

Ou, com ambiente virtual `pip` ativado:

```bash
pytest
```
