"""Tests for examples/smallville_sim.py — one tick with FakeChatModel.

Verifies that the Smallville update chain (plans, activity, memory write,
conversation parse) lands on the world correctly without a live model.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
import yaml

# ---------------------------------------------------------------------------
# Make the examples/ directory importable
# ---------------------------------------------------------------------------

_EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(_EXAMPLES))

import smallville_sim as sv  # noqa: E402

from tests.fakes import FakeChatModel, ai  # noqa: E402
import hoppers as hop  # noqa: E402


# ---------------------------------------------------------------------------
# Fixture: load Smallville prompt templates once per module
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True, scope="module")
def _load_prompts():
    """Load prompts.yaml from the cloned repo before any test runs."""
    sv.load_prompts()


# ---------------------------------------------------------------------------
# World factory helpers
# ---------------------------------------------------------------------------

def _one_npc_world() -> sv.WorldState:
    """Single-NPC world (Medina) for predictable sequential response ordering."""
    return sv.WorldState(
        locations=[
            sv.Location("Forest", [
                sv.WorldObject("Campfire", "Extinguished"),
                sv.WorldObject("Branches", "Broken"),
            ]),
            sv.Location("Green House", [
                sv.WorldObject("Kitchen", "Unoccupied"),
            ]),
        ],
        npcs=[
            sv.NPC(
                name="Medina",
                traits="curious, calm",
                description="an independent spirit",   # pre-set, skips init call
                location_path="Forest: Campfire",
                activity="Cooking in the forest campfire",
                last_activity="gathering wood",
                emoji="🔥",
                memory=[
                    sv.MemEntry("Likes to cook",          sv.MemType.CHARACTERISTIC, 7.0),
                    sv.MemEntry("Lives alone in the forest", sv.MemType.CHARACTERISTIC, 5.0),
                ],
            )
        ],
    )


def _two_npc_world() -> sv.WorldState:
    """Two-NPC world so a conversation partner can be found."""
    world = _one_npc_world()
    world.npcs.append(
        sv.NPC(
            name="Jonas",
            traits="friendly, diligent",
            description="a helpful neighbour",
            location_path="Green House: Kitchen",
            activity="Preparing breakfast",
            last_activity="watering plants",
            emoji="🌿",
            memory=[],
        )
    )
    return world


# ---------------------------------------------------------------------------
# Helper: build app + attach session to NPC
# ---------------------------------------------------------------------------

def _make_app_and_session(
    world: sv.WorldState,
    llm: FakeChatModel,
    npc: sv.NPC,
) -> tuple[hop.App, hop.Session]:
    agent = hop.Agent("Answer only in the requested format.", llm=llm)
    app   = hop.App(agents={"villager": agent}, max_steps=1)
    session = app.session(
        npc.name.lower(),
        role="villager",
        instruction=(
            f"Name: {npc.name}\n"
            f"Innate Traits: {npc.traits}\n"
            f"Characteristics: {npc.description}"
        ),
    )
    npc.session = session
    return app, session


# ---------------------------------------------------------------------------
# Test 1: plans update and activity change with no conversation
# ---------------------------------------------------------------------------

async def test_plans_and_activity_no_conversation() -> None:
    """Plans are rebuilt, activity changes, and the observation is stored."""
    world = _one_npc_world()
    npc   = world.npcs[0]

    # Scripted LLM responses in the order the cognitive steps call them:
    #  1. reaction (observation given, plans are empty → update)
    #  2. long-term plans
    #  3. short-term plans
    #  4. current activity
    #  5. combine sentences  (activity changed → object states needed)
    #  6. object states
    llm = FakeChatModel(responses=[
        ai(content=(
            "Reasoning: A stranger approaching is notable.\n"
            "Answer: Yes, Medina would react.\n"
            "Conversation: No"
        )),
        ai(content="8:00 am at Forest: Campfire, stoke the campfire and have breakfast"),
        ai(content="8:00 am at Forest: Campfire, stoke the campfire"),
        ai(content=(
            "Activity: stoking the campfire\n"
            "Location: Forest: Campfire\n"
            "Emoji: 🔥"
        )),
        ai(content="Medina is no longer cooking and is now stoking the campfire"),
        ai(content="Campfire: Lit\nBranches: Broken"),
    ])

    sim_time  = sv.SIM_START + sv.timedelta(minutes=sv.STEP_MINUTES)
    conv_lock = asyncio.Lock()

    async with _make_app_and_session(world, llm, npc)[0] as app:
        # Re-attach session (previous context manager gone)
        agent = hop.Agent("Answer only in the requested format.", llm=llm)
        app2  = hop.App(agents={"villager": agent}, max_steps=1)

    # Run inside a fresh App context
    llm2 = FakeChatModel(responses=[
        ai(content=(
            "Reasoning: A stranger approaching is notable.\n"
            "Answer: Yes, Medina would react.\n"
            "Conversation: No"
        )),
        ai(content="8:00 am at Forest: Campfire, stoke the campfire and have breakfast"),
        ai(content="8:00 am at Forest: Campfire, stoke the campfire"),
        ai(content=(
            "Activity: stoking the campfire\n"
            "Location: Forest: Campfire\n"
            "Emoji: 🔥"
        )),
        ai(content="Medina is no longer cooking and is now stoking the campfire"),
        ai(content="Campfire: Lit\nBranches: Broken"),
    ])
    agent2 = hop.Agent("Answer only in the requested format.", llm=llm2)
    world2 = _one_npc_world()
    npc2   = world2.npcs[0]

    async with hop.App(agents={"villager": agent2}, max_steps=1) as app3:
        npc2.session = app3.session(
            "medina", role="villager",
            instruction=(
                f"Name: {npc2.name}\n"
                f"Innate Traits: {npc2.traits}\n"
                f"Characteristics: {npc2.description}"
            ),
        )
        await sv._update_npc(
            npc2,
            "A stranger appears near the campfire",
            world2, app3, None, conv_lock, 1, sim_time, verbose=False,
        )

    # Plans were updated
    assert npc2.long_plans, "long-term plans should be non-empty"
    assert npc2.short_plans, "short-term plans should be non-empty"

    # Activity changed to what the LLM returned
    assert "campfire" in npc2.activity.lower(), (
        f"activity should mention campfire; got: {npc2.activity!r}"
    )
    assert npc2.location_path == "Forest: Campfire"
    assert npc2.emoji == "🔥"

    # Observation was written to local memory
    assert any(
        "stranger" in m.description.lower() for m in npc2.memory
    ), "observation should appear in NPC memory"

    # Object state updated
    campfire = world2.get_location("Forest").objects[0]
    assert campfire.state == "Lit", f"Campfire should be Lit; got {campfire.state!r}"


# ---------------------------------------------------------------------------
# Test 2: conversation lines land in both NPCs' memory
# ---------------------------------------------------------------------------

async def test_conversation_stored_in_both_npcs() -> None:
    """When reaction says yes to conversation, dialog lines reach both NPCs."""
    world = _two_npc_world()
    medina = world.npcs[0]
    jonas  = world.npcs[1]
    jonas.location_path = "Forest: Campfire"  # same place as Medina so they can talk

    sim_time  = sv.SIM_START + sv.timedelta(minutes=sv.STEP_MINUTES)
    conv_lock = asyncio.Lock()

    # Responses for Medina's cognitive steps:
    #  1. reaction → yes plans, yes conversation with Jonas
    #  2. long-term plans
    #  3. short-term plans
    #  4. current activity (activity changes from initial)
    #  5. conversation with Jonas
    #  6. combine sentences
    #  7. object states
    llm = FakeChatModel(responses=[
        ai(content=(
            "Reasoning: Jonas is here.\n"
            "Answer: Yes, Medina would react.\n"
            "Conversation: Yes, with Jonas to discuss the fire."
        )),
        ai(content="8:00 am at Forest: Campfire, talk with Jonas about the fire"),
        ai(content="8:00 am at Forest: Campfire, greet Jonas"),
        ai(content=(
            "Medina: Good morning Jonas! What brings you here?\n"
            "Jonas: I smelled your cooking from the green house!"
        )),
        ai(content=(
            "Activity: talking with Jonas\n"
            "Location: Forest: Campfire\n"
            "Emoji: 💬"
        )),
        ai(content="Medina is no longer cooking and is now talking with Jonas"),
        ai(content="Campfire: Lit"),
    ])

    agent = hop.Agent("Answer only in the requested format.", llm=llm)

    async with hop.App(agents={"villager": agent}, max_steps=1) as app:
        medina.session = app.session(
            "medina", role="villager",
            instruction=(
                f"Name: {medina.name}\n"
                f"Innate Traits: {medina.traits}\n"
                f"Characteristics: {medina.description}"
            ),
        )
        # Jonas needs a session too (hm.write targets it)
        jonas.session = app.session(
            "jonas", role="villager",
            instruction=(
                f"Name: {jonas.name}\n"
                f"Innate Traits: {jonas.traits}\n"
                f"Characteristics: {jonas.description}"
            ),
        )

        await sv._update_npc(
            medina,
            "Jonas walks up to the campfire",
            world, app, None, conv_lock, 1, sim_time, verbose=False,
        )

    # Both NPCs should have the conversation lines
    medina_lines = [m.description for m in medina.memory if ":" in m.description]
    jonas_lines  = [m.description for m in jonas.memory  if ":" in m.description]

    assert medina_lines, "Medina should have conversation lines in memory"
    assert jonas_lines,  "Jonas should have conversation lines in memory"

    # The same lines should appear in both memories
    assert set(medina_lines) == set(jonas_lines), (
        "Both NPCs should share the same conversation lines"
    )

    # Lines should follow Name: message format
    for line in medina_lines:
        speaker, _, _ = line.partition(":")
        assert speaker.strip(), f"Speaker name missing in: {line!r}"

    assert medina.session is not None and jonas.session is not None
    assert "Good morning Jonas" in medina.session.short_memory
    assert "Good morning Jonas" in jonas.session.short_memory
    assert any("Jonas" in (m.content or "") for m in medina.session.history)


def test_remember_talk_writes_session_history() -> None:
    session = hop.Session("n", role="villager", instruction="x")
    sv.remember_talk(session, "Medina: Hello")
    sv.remember_talk(session, "John: Hi")
    assert session.short_memory == "Medina: Hello\nJohn: Hi"
    assert len(session.history) == 2


# ---------------------------------------------------------------------------
# Test 3: memory entry types are correct
# ---------------------------------------------------------------------------

async def test_observation_memory_type() -> None:
    """The observation stored at the end of update_npc has MemType.OBSERVATION."""
    world = _one_npc_world()
    npc   = world.npcs[0]

    sim_time  = sv.SIM_START + sv.timedelta(minutes=sv.STEP_MINUTES)
    conv_lock = asyncio.Lock()

    # Minimal responses: reaction says no, activity unchanged → no plan/object calls
    llm = FakeChatModel(responses=[
        ai(content=(
            "Reasoning: nothing noteworthy.\n"
            "Answer: No, Medina would not react.\n"
            "Conversation: No"
        )),
        # current activity — keep same location so no object state call
        ai(content=(
            "Activity: Cooking in the forest campfire\n"
            "Location: Forest: Campfire\n"
            "Emoji: 🔥"
        )),
    ])
    agent = hop.Agent(".", llm=llm)

    async with hop.App(agents={"villager": agent}, max_steps=1) as app:
        npc.session = app.session(
            "medina", role="villager",
            instruction=f"Name: {npc.name}",
        )
        await sv._update_npc(
            npc,
            "A bird flies overhead",
            world, app, None, conv_lock, 1, sim_time, verbose=False,
        )

    obs_entries = [m for m in npc.memory if m.mem_type == sv.MemType.OBSERVATION]
    assert obs_entries, "At least one OBSERVATION memory entry should exist"
    assert any("bird" in m.description.lower() for m in obs_entries), (
        "The bird observation should be stored"
    )


# ---------------------------------------------------------------------------
# Test 4: render helper
# ---------------------------------------------------------------------------

def test_render_simple_variable() -> None:
    assert sv._render("Hello {{name}}!", {"name": "World"}) == "Hello World!"


def test_render_dotted_path() -> None:
    assert sv._render("{{a.b}}", {"a": {"b": "deep"}}) == "deep"


def test_render_list_section() -> None:
    result = sv._render(
        "{{#items}}{{description}}; {{/items}}",
        {"items": [{"description": "one"}, {"description": "two"}]},
    )
    assert result == "one; two; "


def test_render_empty_section() -> None:
    result = sv._render("{{#items}}{{description}}{{/items}}", {"items": []})
    assert result == ""


def test_render_missing_variable() -> None:
    assert sv._render("{{missing}}", {}) == ""


# ---------------------------------------------------------------------------
# Test 5: world helpers
# ---------------------------------------------------------------------------

def test_world_set_object_state() -> None:
    world = _one_npc_world()
    world.set_object_state("Campfire", "Lit")
    assert world.locations[0].objects[0].state == "Lit"


def test_world_get_npc_case_insensitive() -> None:
    world = _two_npc_world()
    assert world.get_npc("medina") is world.npcs[0]
    assert world.get_npc("JONAS")  is world.npcs[1]
    assert world.get_npc("nobody") is None


def test_world_description_includes_locations() -> None:
    world = _one_npc_world()
    desc  = world.description()
    assert "Forest" in desc
    assert "Campfire" in desc


def test_find_partner_excludes_self() -> None:
    world = _two_npc_world()
    assert sv._find_partner("Jonas walks in", world, exclude="Jonas") is None
    assert sv._find_partner("Jonas walks in", world, exclude="Medina") is world.npcs[1]


def test_nearby_only_same_parent_place() -> None:
    world = _two_npc_world()
    medina, jonas = world.npcs
    assert world.nearby(medina) == []
    jonas.location_path = "Forest: Branches"
    assert world.nearby(medina) == [jonas]
    assert "Jonas is here" in sv.nearby_observation(medina, world)


def test_player_in_park_is_visible_to_npc() -> None:
    world = sv._build_game_world()
    john = world.get_npc("John")
    world.player_location = "central park: trampoline"
    world.player_name = "You"
    assert world.player_is_near(john)
    seen = sv.nearby_observation(john, world)
    assert "visitor named You" in seen


def test_resolve_location_fuzzy() -> None:
    world = sv._build_game_world()
    assert sv.resolve_location("central park bench", world, "x") == "central park: bench"
    assert sv.resolve_location("nope", world, "fallback") == "fallback"


def test_choose_next_place_leaves_current() -> None:
    world = sv._build_game_world()
    john = world.get_npc("John")
    assert john is not None
    nxt = sv.choose_next_place(john, world)
    assert nxt != john.location_path
    assert nxt in world.all_location_names()


# ---------------------------------------------------------------------------
# Phaser / HTTP compatibility
# ---------------------------------------------------------------------------

def test_split_location_path() -> None:
    assert sv.split_location_path("ice cream shop: counter") == (
        "ice cream shop",
        "counter",
    )
    assert sv.split_location_path("school: classroom: desk") == (
        "school: classroom",
        "desk",
    )
    assert sv.split_location_path("basketball court") == ("basketball court", "")


def test_agent_to_json_matches_phaser_reconstruction() -> None:
    npc = _one_npc_world().npcs[0]
    npc.location_path = "ice cream shop: counter"
    npc.activity = "scooping ice cream"
    npc.emoji = "🍦"
    payload = sv.agent_to_json(npc)
    reconstructed = payload["location"] + ": " + payload["object"]
    assert reconstructed == "ice cream shop: counter"
    assert payload["action"] == "scooping ice cream"
    assert payload["name"] == "Medina"


def test_game_world_has_phaser_agents() -> None:
    world = sv._build_game_world()
    names = {n.name for n in world.npcs}
    assert names == {"Medina", "John", "Amelia", "Adam"}
    assert "ice cream shop: counter" in world.all_location_names()
    assert "central park: bench" in world.all_location_names()


async def _http_call(
    host: str, port: int, method: str, path: str, body: bytes = b""
) -> tuple[int, dict]:
    import json

    reader, writer = await asyncio.open_connection(host, port)
    req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii") + body
    writer.write(req)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()
    header, _, rest = raw.partition(b"\r\n\r\n")
    status = int(header.split()[1])
    payload = json.loads(rest.decode() or "{}")
    return status, payload


async def test_http_ping_state_and_create_agent() -> None:
    llm = FakeChatModel(responses=[])
    agent = hop.Agent(".", llm=llm)
    world = sv._build_game_world()
    async with hop.App(agents={"villager": agent}, max_steps=1) as app:
        sim = sv.Simulation(world, app, None, verbose=False)
        sim.attach_all()
        server = await asyncio.start_server(
            lambda r, w: sv._http_client(r, w, sim), "127.0.0.1", 0
        )
        port = server.sockets[0].getsockname()[1]
        async with server:
            status, ping = await _http_call("127.0.0.1", port, "GET", "/ping")
            assert status == 200
            assert ping["ping"] == "pong"

            status, state = await _http_call("127.0.0.1", port, "GET", "/state")
            assert status == 200
            names = {a["name"] for a in state["agents"]}
            assert names >= {"Medina", "John", "Amelia", "Adam"}
            medina = next(a for a in state["agents"] if a["name"] == "Medina")
            assert medina["location"] + ": " + medina["object"] == "ice cream shop: counter"

            status, created = await _http_call(
                "127.0.0.1",
                port,
                "POST",
                "/agents",
                b'{"name":"Lila","location":"central park: trampoline","activity":"playing","memories":["Lila is a trader"]}',
            )
            assert status == 200
            assert created["success"] is True
            assert world.get_npc("Lila") is not None

            status, loc = await _http_call(
                "127.0.0.1",
                port,
                "POST",
                "/objects",
                b'{"parent":"Forest","name":"Pond","state":"still"}',
            )
            assert status == 200
            assert any(
                item["name"] == "Forest: Pond"
                for item in world.locations_to_json()
            )
