from langgraph.checkpoint.memory import InMemorySaver

from app.agents.synthesizer import respond
from app.graph.builder import build_graph
from app.graph.state import new_turn_input


def run(graph, q, sid="t1", image_id=None):
    cfg = {"configurable": {"thread_id": sid}}
    events = list(graph.stream(new_turn_input(q, image_id), cfg, stream_mode="custom"))
    events += [{"event": ev, **data} for ev, data in respond(graph, cfg)]
    return graph.get_state(cfg).values, events


def test_condition_question_uses_kb(fake):
    g = build_graph(InMemorySaver())
    state, events = run(g, "what triggers my eczema?")
    assert state["intent"] == "knowledge_base"
    assert fake.retrieve_calls[0]["conditions"] == ["eczema"]
    assert fake.web_calls == []  # grade sufficient -> no web
    assert "Soap, heat and wool" in fake.prompts[-1]  # the chunk reaches the synthesizer
    assert "".join(e["text"] for e in events if e["event"] == "token") == state["messages"][-1]["content"]
    assert [m["role"] for m in state["messages"]] == ["user", "assistant"]


def test_insufficient_kb_falls_back_to_web(fake):
    fake.grade = "insufficient"
    g = build_graph(InMemorySaver())
    state, _ = run(g, "newest eczema cream")
    assert fake.web_calls, "web agent should run"
    assert "Soap, heat and wool" in fake.prompts[-1] and "Web info" in fake.prompts[-1]
    assert state["web_results"]


def test_latest_info_goes_straight_to_web(fake):
    fake.route["intent"] = "web_search"
    g = build_graph(InMemorySaver())
    state, _ = run(g, "latest FDA approved psoriasis drug 2026")
    assert fake.web_calls and not fake.retrieve_calls


def test_general_chat_skips_retrieval(fake):
    fake.route["intent"] = "chitchat"
    g = build_graph(InMemorySaver())
    state, _ = run(g, "hi, what can you do?")
    assert not fake.retrieve_calls and not fake.web_calls


def test_memory_across_turns(fake):
    g = build_graph(InMemorySaver())
    run(g, "what is psoriasis?", sid="mem")
    state, _ = run(g, "is it contagious?", sid="mem")
    assert len(state["messages"]) == 4
    assert "what is psoriasis?" in fake.prompts[-1]  # history reaches the synthesizer
    assert fake.prompts[-1].count("is it contagious?") == 1  # the current question is not repeated as history
    assert state["rag_chunks"]  # per-turn fields were reset and refilled


def test_image_analysis_path(fake, tmp_path, monkeypatch):
    from app.services import images

    monkeypatch.setattr(images, "load", lambda i: (b"img", "image/jpeg"))
    fake.vision = {
        "is_skin_image": True, "image_quality": "good", "quality_issue": "", "lesion_type": "plaques",
        "color": "red", "distribution": "symmetric", "body_location": "elbows", "texture": "scaly",
        "description": "Red scaly plaques",
        "possible_conditions": [{"name": "Plaque psoriasis", "condition_key": "psoriasis",
                                 "likelihood": "moderate", "reasoning": "silvery scale"}],
    }
    g = build_graph(InMemorySaver())
    state, events = run(g, "what is this?", image_id="x" * 32 + ".jpg")
    assert state["intent"] == "image"
    assert "psoriasis" in fake.retrieve_calls[0]["conditions"]
    assert "not a diagnosis" in state["messages"][-1]["content"]
    assert any(e["event"] == "vision" for e in events)


def test_poor_image_skips_rag(fake, monkeypatch):
    from app.services import images

    monkeypatch.setattr(images, "load", lambda i: (b"img", "image/jpeg"))
    fake.vision = {
        "is_skin_image": True, "image_quality": "poor", "quality_issue": "blurry", "lesion_type": "",
        "color": "", "distribution": "", "body_location": "", "texture": "", "description": "",
        "possible_conditions": [],
    }
    g = build_graph(InMemorySaver())
    run(g, "", image_id="y" * 32 + ".jpg")
    assert not fake.retrieve_calls


def test_condition_hint_goes_to_llm_and_llm_decides(fake):
    # The UI hint is shown to the router LLM, but the LLM's conditions are final.
    fake.route["conditions"] = ["eczema"]
    g = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "hint"}}
    list(g.stream(new_turn_input("how to treat it", None, "rosacea"), cfg, stream_mode="custom"))
    assert "rosacea" in fake.prompts[0]
    assert fake.retrieve_calls[0]["conditions"] == ["eczema"]


def test_partial_kb_also_uses_web(fake):
    fake.grade = "partial"
    g = build_graph(InMemorySaver())
    state, _ = run(g, "eczema and swimming pools")
    assert fake.retrieve_calls and fake.web_calls
    assert state["rag_chunks"] and state["web_results"]


def test_image_with_insufficient_kb_goes_to_web(fake, monkeypatch):
    from app.services import images

    monkeypatch.setattr(images, "load", lambda i: (b"img", "image/jpeg"))
    fake.grade = "insufficient"
    fake.vision = {
        "is_skin_image": True, "image_quality": "good", "quality_issue": "", "lesion_type": "patches",
        "color": "white", "distribution": "patchy", "body_location": "hands", "texture": "smooth",
        "description": "depigmented patches",
        "possible_conditions": [{"name": "Vitiligo", "condition_key": "vitiligo",
                                 "likelihood": "moderate", "reasoning": "sharp white patches"}],
    }
    g = build_graph(InMemorySaver())
    run(g, "", image_id="z" * 32 + ".jpg")
    assert fake.retrieve_calls and fake.web_calls
    assert "Vitiligo" in fake.web_calls[0]


def test_question_is_saved_before_the_answer(fake):
    g = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "early"}}
    list(g.stream(new_turn_input("what is this?", "a.jpg"), cfg, stream_mode="custom"))  # no respond() yet
    assert g.get_state(cfg).values["messages"] == [{"role": "user", "content": "what is this?", "image_id": "a.jpg"}]
