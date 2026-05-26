from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any

from uagents import Agent, Context, Model


class CampaignIdeasRequest(Model):
    brief: str


class CampaignIdeasResponse(Model):
    result: str


AGENT_NAME = os.environ.get("CAMPAIGN_IDEAS_AGENT_NAME", "campaign_generator")
AGENT_SEED = os.environ.get(
    "CAMPAIGN_IDEAS_AGENT_SEED",
    "omega claw local campaign generator development seed",
)
AGENT_PORT = int(os.environ.get("CAMPAIGN_IDEAS_AGENT_PORT", "8010"))
AGENT_ENDPOINTS = [
    endpoint.strip()
    for endpoint in os.environ.get(
        "CAMPAIGN_IDEAS_AGENT_ENDPOINTS",
        f"http://127.0.0.1:{AGENT_PORT}/submit",
    ).split(",")
    if endpoint.strip()
]
OLLAMA_BASE_URL = (
    os.environ.get("OLLAMA_BASE_URL")
    or os.environ.get("OLLAMA_HOST")
    or "http://127.0.0.1:11434"
).rstrip("/")
CAMPAIGN_IDEAS_MODEL = os.environ.get("CAMPAIGN_IDEAS_MODEL", "qwen2.5:14b")
OLLAMA_TIMEOUT = int(os.environ.get("CAMPAIGN_IDEAS_OLLAMA_TIMEOUT", "120"))
CAMPAIGN_IDEA_COUNT = 3
CAMPAIGN_IDEAS_STORE_PATH = os.environ.get(
    "CAMPAIGN_IDEAS_STORE_PATH",
    os.path.join(os.path.dirname(__file__), "campaign_ideas.json"),
)


agent = Agent(
    name=AGENT_NAME,
    seed=AGENT_SEED,
    port=AGENT_PORT,
    endpoint=AGENT_ENDPOINTS,
)


def _field(brief: str, *names: str) -> str:
    labels = "|".join(re.escape(name) for name in names)
    pattern = rf"(?:^|[;,\n])\s*(?:{labels})\s*:\s*([^;\n]+)"
    match = re.search(pattern, brief, flags=re.IGNORECASE)
    return " ".join(match.group(1).split()) if match else ""


def _brief_context(brief: str) -> dict[str, str]:
    
    return {
        "brand": brief["company"],
        "campaign":brief["campaign"],
        "audience": brief["audience"],
        "goal": brief["goal"],
        "tone": brief["tone"],
    }


def _stable_pick(items: list[str], seed: str, index: int) -> str:
    digest = sha256(f"{seed}:{index}".encode("utf-8")).digest()
    return items[digest[0] % len(items)]


def _coerce_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [" ".join(str(item).split()) for item in value if str(item).strip()]
    if isinstance(value, str):
        return [
            " ".join(item.split())
            for item in re.split(r"[,;]", value)
            if item.strip()
        ]
    return []


def _normalize_idea(raw: dict[str, Any], context: dict[str, str], index: int) -> dict[str, Any]:
    name = raw.get("name") or raw.get("idea") or raw.get("title") or f"Idea {index}"
    theme = raw.get("theme") or raw.get("angle") or _stable_pick(
        [
            "Social Proof",
            "Product Ritual",
            "Transformation",
            "Community Participation",
            "Local Relevance",
        ],
        context["brand"],
        index,
    )
    channels = _coerce_list(raw.get("channels"))

    return {
        "name": " ".join(str(name).split()),
        "theme": " ".join(str(theme).split()),
        "hook": " ".join(str(raw.get("hook", "")).split()),
        "channels": channels or ["short-form video", "social posts", "landing page"],
        "activation": " ".join(str(raw.get("activation", "")).split()),
        "why_it_fits": " ".join(
            str(raw.get("why_it_fits") or raw.get("why") or "").split()
        ),
    }


def _payload_from_ideas(
    brief: str,
    ideas: list[dict[str, Any]],
    source: str,
    raw_text: str = "",
    warning: str = "",
) -> dict[str, Any]:
    context = _brief_context(brief)
    normalized = [
        _normalize_idea(idea, context, index)
        for index, idea in enumerate(ideas[:CAMPAIGN_IDEA_COUNT], 1)
    ]
    while len(normalized) < CAMPAIGN_IDEA_COUNT:
        index = len(normalized) + 1
        normalized.append(
            _normalize_idea(
                {
                    "name": f"Focused Campaign {index}",
                    "theme": "Practical Growth",
                    "hook": (
                        f"A simple campaign that connects {context['product']} "
                        f"to a clear need for {context['audience']}."
                    ),
                    "channels": ["short-form video", "social posts", "landing page"],
                    "activation": (
                        "Launch with one clear offer, one proof point, and one "
                        "repeatable call to action."
                    ),
                    "why_it_fits": (
                        f"It supports the goal to {context['goal']} while keeping "
                        f"the tone {context['tone']}."
                    ),
                },
                context,
                index,
            )
        )
    themes: dict[str, dict[str, Any]] = {}

    for idea in normalized:
        theme = idea["theme"]
        themes.setdefault(theme, {"theme": theme, "ideas": []})
        themes[theme]["ideas"].append(idea)

    payload = {
        "brand": context["brand"],
        "brief": context,
        "themes": themes,
        "ideas": normalized,
        "source": source,
    }
    if raw_text:
        payload["raw_text"] = raw_text
    if warning:
        payload["warning"] = warning
    if source == "ollama":
        payload["model"] = CAMPAIGN_IDEAS_MODEL
    return payload


def _fallback_ideas(brief: str, warning: str = "") -> dict[str, Any]:
    context = _brief_context(brief)
    audience = context["audience"]
    goal = context["goal"]
    tone = context["tone"]

    channels = [
        ["short-form video", "creator posts", "landing page"],
        ["email", "paid social", "retargeting"],
        ["out-of-home", "local events", "social proof"],
        ["community challenge", "UGC", "influencer seeding"],
        ["search", "comparison content", "sales enablement"],
    ]
    angles = [
        "make the customer the proof",
        "turn the product benefit into a repeatable ritual",
        "show the before-and-after transformation",
        "borrow credibility from real moments of use",
        "make sharing the idea feel like participation",
    ]

    ideas = []
    templates = [
        (
            "Proof Week",
            "A seven-day sequence where real users show one concrete win from {product}.",
            "Launch with three proof stories, then ask {audience} to share their own version.",
        ),
        (
            "Built For This",
            "A campaign that places {product} inside the exact high-pressure moments {audience} cares about.",
            "Create short scenes around common pain points and end each with a simple branded action.",
        ),
        (
            "The Switch",
            "A direct comparison story that dramatizes life before and after choosing {brand}.",
            "Use split-screen creative across video, ads, and landing pages to make the value obvious fast.",
        ),
        (
            "Pass The Brief",
            "A participatory idea where customers remix the brand promise in their own words.",
            "Seed creators with prompts, then turn the best responses into ads and community posts.",
        ),
        (
            "Local Signal",
            "A locally grounded campaign that makes {brand} feel visible in places the audience already trusts.",
            "Pair small events or partnerships with social content that captures authentic participation.",
        ),
    ]

    for index, (name, hook, activation) in enumerate(templates[:CAMPAIGN_IDEA_COUNT], 1):
        picked_channels = _stable_pick(channels, brief, index)
        ideas.append(
            {
                "name": name,
                "theme": _stable_pick(angles, brief, index).title(),
                "hook": hook.format(**context),
                "activation": activation.format(**context),
                "channels": picked_channels,
                "why_it_fits": (
                    f"It supports the goal to {goal} with a {tone} tone and gives "
                    f"{audience} a concrete reason to care."
                ),
            }
        )

    return _payload_from_ideas(
        brief,
        ideas,
        source="deterministic fallback",
        warning=warning,
    )


def _format_ideas(payload: dict[str, Any]) -> str:
    ideas = []
    for idea in payload.get("ideas", []):
        channels = idea.get("channels", [])
        ideas.append(
            {
                "name": idea.get("name", ""),
                "theme": idea.get("theme", ""),
                "hook": idea.get("hook", ""),
                "channels": channels if isinstance(channels, list) else [channels],
                "activation": idea.get("activation", ""),
            }
        )

    result = {
        "brand": payload.get("brand", ""),
        "campaign": payload.get("brief", {}).get("campaign", ""),
        "audience": payload.get("brief", {}).get("audience", ""),
        "goal": payload.get("brief", {}).get("goal", ""),
        "tone": payload.get("brief", {}).get("tone", ""),
        "ideas": ideas,
        "message": payload.get("warning", "new campign ideas generated"),  
        "reused": False,                           
    }

    return json.dumps(result, ensure_ascii=False, indent=2)


def _extract_json_object(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _ideas_from_text(text: str) -> list[dict[str, Any]]:
    ideas = []
    blocks = re.split(r"\n\s*\n(?=\s*IDEA\s*:)", text, flags=re.IGNORECASE)

    for block in blocks:
        if not re.search(r"IDEA\s*:", block, flags=re.IGNORECASE):
            continue

        def field(name: str) -> str:
            pattern = rf"{name}\s*:\s*(.*?)(?=\n[A-Z_ ]+\s*:|\Z)"
            match = re.search(pattern, block, flags=re.IGNORECASE | re.DOTALL)
            return " ".join(match.group(1).split()) if match else ""

        ideas.append(
            {
                "name": field("IDEA"),
                "theme": field("THEME"),
                "hook": field("HOOK"),
                "channels": field("CHANNELS"),
                "activation": field("ACTIVATION"),
                "why_it_fits": field("WHY"),
            }
        )

    return ideas


def _ollama_ideas(brief: dict|str) -> dict[str, Any] | None:
    if isinstance(brief, str):
        brief = json.loads(brief)

    campignBrief = {
        "brand": brief["company"],
        "campaign-title": brief["campaign"],
        "audience": brief["audience"],
        "goal": brief["goal"],
        "tone": brief["tone"],
    }
    if brief["context"]:
        companyContext=brief["context"]
    else:
        companyContext = f"browse the internet about {brief.company} for more context"
    try:
        payload = {
            "model": CAMPAIGN_IDEAS_MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Generate practical brand campaign ideas. Return valid JSON only, "
                        "with no markdown or commentary. The schema is "
                        "{\"ideas\":[{\"name\":\"...\",\"theme\":\"...\","
                        "\"hook\":\"...\",\"channels\":[\"...\"],"
                        "\"activation\":\"...\"}]}. "
                        f"Return exactly {CAMPAIGN_IDEA_COUNT} ideas."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Brief of this particular campign:\n"
                        f"{campignBrief}\n\n"
                        "some background context about the company in general:\n"
                        f"{companyContext}\n\n"
                        "For each idea include name, theme, hook, channels, and activation."
                    ),
                },
            ],
            "options": {"temperature": 0.8},
        }
        
        request = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))

        content = data.get("message", {}).get("content") or data.get("response")
        if not content:
            return None

        parsed = _extract_json_object(content)
        if isinstance(parsed, dict) and isinstance(parsed.get("ideas"), list):
            return _payload_from_ideas(
                brief,
                parsed["ideas"],
                source="ollama",
                raw_text=content,
            )

        text_ideas = _ideas_from_text(content)
        if text_ideas:
            return _payload_from_ideas(
                brief,
                text_ideas,
                source="ollama",
                raw_text=content,
                warning="Ollama returned text instead of JSON; parsed best-effort.",
            )

        return _fallback_ideas(
            brief,
            warning="Ollama returned an unparseable response; used fallback ideas.",
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return _fallback_ideas(
            brief,
            warning=(
                "Ollama generation failed; used fallback ideas. "
                f"HTTP {exc.code} from {OLLAMA_BASE_URL}/api/chat: {detail}"
            ),
        )
    except Exception as exc:
        return _fallback_ideas(
            brief,
            warning=f"Ollama generation failed; used fallback ideas. {exc}",
        )


def _load_campaign_store() -> dict[str, Any]:
    if not os.path.exists(CAMPAIGN_IDEAS_STORE_PATH):
        return {}

    try:
        with open(CAMPAIGN_IDEAS_STORE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _concept_key(brief: dict[str, str]) -> str:
    product = brief.get("campaign", "").strip()
    goal = brief.get("goal", "").strip()
    if product and goal:
        return f"{product}"
    if product:
        return product
    return "concept-idea"


def _store_campaign_result(payload: dict[str, Any]) -> str:
    brand = payload.get("brand") or "the brand"
    generated_time = datetime.now(timezone.utc).isoformat()
    brief = payload.get("brief", {})
    store = _load_campaign_store()
    concept = _concept_key(brief)
    hooks = []
    ideas = []
    themes = []

    for idea in payload.get("ideas", []):
        hook = idea.get("hook", "")
        if hook and hook not in hooks:
            hooks.append(hook)
        theme = idea.get("theme", "")
        if theme and theme not in themes:
            themes.append(theme)

        ideas.append(
            {
                "name": idea.get("name", concept),
                "theme": theme,
                "hook": hook,
                "activation": idea.get("activation", ""),
                "channels": idea.get("channels", []),
            }
        )

    if brand not in store or not isinstance(store[brand], dict):
        store[brand] = {}

    store[brand][concept] = {
        "theme": themes[0] if len(themes) == 1 else themes,
        "ideas": ideas,
        "audience": brief.get("audience", ""),
        "tone": brief.get("tone", ""),
        "goal": brief.get("goal", ""),
        "hooks": hooks,
        "generated_time": generated_time,
    }

    directory = os.path.dirname(CAMPAIGN_IDEAS_STORE_PATH)
    if directory:
        os.makedirs(directory, exist_ok=True)

    tmp_path = f"{CAMPAIGN_IDEAS_STORE_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(store, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, CAMPAIGN_IDEAS_STORE_PATH)
    return CAMPAIGN_IDEAS_STORE_PATH


def _find_existing_campaign_result(brief: dict) -> str | None:
    store = _load_campaign_store()
    context = _brief_context(brief)
    brand_record = store.get(context["brand"])
    if not isinstance(brand_record, dict) or not brand_record:
        return None

    concept = brief["campaign"]
    record = brand_record.get(concept)
    if not isinstance(record, dict):
        return None

    ideas = []
    for idea in record.get("ideas", [])[:CAMPAIGN_IDEA_COUNT]:
        channels = idea.get("channels", [])
        ideas.append({
            "name": idea.get("name", concept),
            "theme": idea.get("theme", record.get("theme", "")),
            "hook": idea.get("hook", ""),
            "channels": channels if isinstance(channels, list) else [channels],
            "activation": idea.get("activation", ""),
        })

    result = {
        "brand": context["brand"],
        "campaign": concept,
        "ideas": ideas,
        "message": "Reused stored campaign concepts for this brand.", 
        "reused": True,                                               
    }
    return json.dumps(result, ensure_ascii=False, indent=2)

def generate_campaign_ideas(brief: str, force_refresh: bool = False) -> str:
    data = json.loads(brief)
    if not data:
        return json.dumps({
            "error": "campaign brief is empty",
            "warning": None,   # always present
            "reused": False,   # always present
        })

    if not force_refresh:
        existing = _find_existing_campaign_result(data)
        if existing:
            return existing

    payload = _ollama_ideas(brief)
    store_path = _store_campaign_result(payload)
    result = json.loads(_format_ideas(payload))
    result["stored"] = store_path
    return json.dumps(result, ensure_ascii=False, indent=2)


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info("Campaign generator address: %s", agent.address)
    ctx.logger.info("Listening on endpoints: %s", ", ".join(AGENT_ENDPOINTS))


@agent.on_query(model=CampaignIdeasRequest, replies={CampaignIdeasResponse})
async def handle_campaign_ideas(ctx: Context, sender: str, msg: CampaignIdeasRequest):
    ctx.logger.info("Campaign request from %s: %s", sender, msg.brief)
    
    result = generate_campaign_ideas(msg.brief)
    
    await ctx.send(sender, CampaignIdeasResponse(result=result))


if __name__ == "__main__":
    print(f"Campaign generator address: {agent.address}")
    print(f"Export for OmegaClaw: export CAMPAIGN_IDEAS_AGENT_ADDRESS={agent.address}")
    agent.run()
