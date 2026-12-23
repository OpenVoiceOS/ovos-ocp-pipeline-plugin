"""One request can search three times: the skills that the user named, all
skills, and all skills again with MediaType.GENERIC. The real OCPQuery runs
here on a bus with no GUI service."""
import unittest
from threading import Lock

from ovos_bus_client.message import Message
from ovos_utils.fakebus import FakeBus
from ovos_utils.ocp import MediaType

from ocp_pipeline.opm import OCPPipelineMatcher

QUERY = "ovos.common_play.query"


class TestRepeatedSearch(unittest.TestCase):

    def setUp(self):
        self.bus = FakeBus()
        self.sent = []
        self.bus.on("message", lambda m: self.sent.append(Message.deserialize(m)))
        self.pipeline = OCPPipelineMatcher.__new__(OCPPipelineMatcher)
        self.pipeline.bus = self.bus
        self.pipeline.config = {"max_timeout": 5}
        self.pipeline.search_lock = Lock()
        self.pipeline.provider_media_types = []
        self.pipeline.skill_aliases = {"named": ["named"], "other": ["other"]}
        self.pipeline.media2skill = {m: ["named", "other"] for m in MediaType}

    def skill(self, skill_id, answers):
        """A skill that finds *answers*, {(topic, media type): uri}."""
        def search(message):
            uri = answers.get((message.msg_type, message.data["question_type"]))
            data = {"skill_id": skill_id}
            self.bus.emit(message.forward("ovos.common_play.skill.search_start", data))
            self.bus.emit(message.forward(f"{QUERY}.response", {
                **data, "phrase": message.data["phrase"], "searching": False,
                "results": [{"uri": uri, "match_confidence": 50}] if uri else []}))
            self.bus.emit(message.forward("ovos.common_play.skill.search_end", data))

        self.bus.on(QUERY, search)
        self.bus.on(f"{QUERY}.{skill_id}", search)

    def search(self, skills):
        results = self.pipeline._execute_query("jazz", media_type=MediaType.MUSIC,
                                               skills=skills, message=Message("test"))
        return [r["uri"] for reply in results for r in reply["results"]]

    def queries(self):
        return [(m.msg_type, m.data["question_type"]) for m in self.sent
                if m.msg_type.startswith(QUERY) and "question_type" in m.data]

    def gui_requests(self):
        return sum(m.msg_type == "gui.status.request" for m in self.sent)

    def test_global_search_after_an_empty_named_skill(self):
        self.skill("named", {})
        self.skill("other", {(QUERY, MediaType.MUSIC): "other.mp3"})
        self.assertEqual(self.search(["named"]), ["other.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (QUERY, MediaType.MUSIC)])
        self.assertLessEqual(self.gui_requests(), 1)

    def test_generic_search_after_two_empty_searches(self):
        self.skill("named", {})
        self.skill("other", {(QUERY, MediaType.GENERIC): "other.mp3"})
        self.assertEqual(self.search(["named"]), ["other.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (QUERY, MediaType.MUSIC),
                                          (QUERY, MediaType.GENERIC)])
        self.assertLessEqual(self.gui_requests(), 1)

    def test_a_result_of_a_named_skill_is_kept_once(self):
        self.skill("named", {(f"{QUERY}.named", MediaType.MUSIC): "named.mp3",
                             (QUERY, MediaType.MUSIC): "again.mp3"})
        self.skill("other", {})
        self.assertEqual(self.search(["named", "other"]), ["named.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (f"{QUERY}.other", MediaType.MUSIC)])
