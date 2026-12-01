"""Tests for paperbot.notifiers."""

from __future__ import annotations

import json

import httpx
import pytest

from paperbot.models import NotifierConfig
from paperbot.notifiers import create_notifier
from paperbot.notifiers.callmebot import CallMeBotNotifier
from paperbot.notifiers.evolution import EvolutionAPINotifier
from paperbot.notifiers.telegram import TelegramNotifier
from paperbot.notifiers.whatsapp_cloud import WhatsAppCloudNotifier


def test_callmebot_notifier_sends_chunks_and_retries() -> None:
    calls: list[httpx.Request] = []
    sleeps: list[float] = []
    attempt = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        calls.append(request)
        attempt += 1
        if attempt == 1:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, text="Message queued")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = CallMeBotNotifier(
        phone="+5511999999999",
        apikey="secret-key",
        client=client,
        sleep_fn=sleeps.append,
    )

    assert notifier.name == "callmebot"
    assert notifier.max_chars == 1500

    notifier.send(["chunk 1", "chunk 2"])

    assert len(calls) == 3
    assert sleeps == [1.0]
    for req in calls:
        assert req.method == "GET"
        assert str(req.url).startswith("https://api.callmebot.com/whatsapp.php")
        assert req.url.params["phone"] == "+5511999999999"
        assert req.url.params["apikey"] == "secret-key"
    assert calls[1].url.params["text"] == "chunk 1"
    assert calls[2].url.params["text"] == "chunk 2"


def test_evolution_api_notifier_payload_and_headers() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(201, json={"status": "sent"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = EvolutionAPINotifier(
        base_url="https://evo.example.com/",
        apikey="evo-key",
        instance="my-instance",
        to="5511988887777",
        client=client,
    )

    assert notifier.name == "evolution_api"
    assert notifier.max_chars == 4096

    notifier.send(["mensagem 1"])

    assert len(calls) == 1
    req = calls[0]
    assert req.method == "POST"
    assert str(req.url) == "https://evo.example.com/message/sendText/my-instance"
    assert req.headers["apikey"] == "evo-key"
    payload = json.loads(req.content.decode("utf-8"))
    assert payload == {"number": "5511988887777", "text": "mensagem 1"}


def test_whatsapp_cloud_notifier_text_and_template_payloads() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"messages": [{"id": "wamid.1"}]})

    # Text mode (no template)
    client_text = httpx.Client(transport=httpx.MockTransport(handler))
    notifier_text = WhatsAppCloudNotifier(
        token="meta-token",
        phone_number_id="123456789",
        to="5511999999999",
        template=None,
        client=client_text,
    )
    assert notifier_text.name == "whatsapp_cloud_api"
    assert notifier_text.max_chars == 4096
    notifier_text.send(["Resumo diario"])

    req_text = calls[0]
    assert req_text.method == "POST"
    assert str(req_text.url).startswith("https://graph.facebook.com/")
    assert str(req_text.url).endswith("/123456789/messages")
    assert req_text.headers["authorization"] == "Bearer meta-token"
    body_text = json.loads(req_text.content.decode("utf-8"))
    assert body_text["messaging_product"] == "whatsapp"
    assert body_text["to"] == "5511999999999"
    assert body_text["type"] == "text"
    assert body_text["text"]["body"] == "Resumo diario"

    # Template mode
    calls.clear()
    client_tpl = httpx.Client(transport=httpx.MockTransport(handler))
    notifier_tpl = WhatsAppCloudNotifier(
        token="meta-token",
        phone_number_id="123456789",
        to="5511999999999",
        template="paperbot_digest",
        client=client_tpl,
    )
    notifier_tpl.send(["Conteudo do digest"])

    req_tpl = calls[0]
    body_tpl = json.loads(req_tpl.content.decode("utf-8"))
    assert body_tpl["messaging_product"] == "whatsapp"
    assert body_tpl["to"] == "5511999999999"
    assert body_tpl["type"] == "template"
    assert body_tpl["template"]["name"] == "paperbot_digest"
    params = body_tpl["template"]["components"][0]["parameters"]
    assert params[0]["type"] == "text"
    assert params[0]["text"] == "Conteudo do digest"


def test_telegram_notifier_payload_and_fault_isolation() -> None:
    calls: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        payload = json.loads(request.content.decode("utf-8"))
        if payload["text"] == "bad":
            return httpx.Response(400, json={"ok": False, "description": "bad"})
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = TelegramNotifier(
        bot_token="123:ABC",
        chat_id="987654",
        client=client,
        sleep_fn=sleeps.append,
    )

    assert notifier.name == "telegram"
    assert notifier.max_chars == 4096

    # First message fails (400), second message must still be sent.
    notifier.send(["bad", "good"])
    assert len(calls) == 2
    assert str(calls[0].url) == "https://api.telegram.org/bot123:ABC/sendMessage"
    assert json.loads(calls[1].content.decode("utf-8"))["chat_id"] == "987654"
    assert json.loads(calls[1].content.decode("utf-8"))["text"] == "good"

    # If every message fails, send() should raise.
    with pytest.raises(RuntimeError):
        notifier.send(["bad"])


def test_create_notifier_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CALLMEBOT_PHONE", "+5511999999999")
    monkeypatch.setenv("CALLMEBOT_APIKEY", "cb-key")
    cb = create_notifier(NotifierConfig(provider="callmebot", mode="digest"))
    assert isinstance(cb, CallMeBotNotifier)
    assert cb.max_chars == 1500

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tg-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "tg-chat")
    tg = create_notifier(NotifierConfig(provider="telegram", mode="per_paper"))
    assert isinstance(tg, TelegramNotifier)
    assert tg.max_chars == 4096

    with pytest.raises(ValueError):
        create_notifier(NotifierConfig(provider="unknown_provider", mode="digest"))
