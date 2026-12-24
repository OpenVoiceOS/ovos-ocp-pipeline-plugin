"""One request can search three times: the skills that the user named, all
skills, and all skills again with MediaType.GENERIC. The real OCPQuery runs
here on a bus with no GUI service."""
import unittest
from functools import partial
from threading import Lock, Timer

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

    def skills(self, **answers):
        """Skills that find *answers*, {(topic, media type): uri} for each one.
        They work at the same time, so all of them start before one ends."""
        def search(message, names=tuple(answers)):
            data = message.data
            for name in names:
                self.reply(message, "skill.search_start", name)
            for name in names:
                uri = answers[name].get((message.msg_type, data["question_type"]))
                self.reply(message, "query.response", name, phrase=data["phrase"],
                           searching=False,
                           results=[{"uri": uri, "match_confidence": 50}] if uri else [])
            for name in names:
                self.reply(message, "skill.search_end", name)

        self.bus.on(QUERY, search)
        for name in answers:
            self.bus.on(f"{QUERY}.{name}", partial(search, names=(name,)))

    def reply(self, message, topic, skill_id, **data):
        self.bus.emit(message.forward(f"ovos.common_play.{topic}",
                                      {"skill_id": skill_id, **data}))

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
        self.skills(named={}, other={(QUERY, MediaType.MUSIC): "other.mp3"})
        self.assertEqual(self.search(["named"]), ["other.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (QUERY, MediaType.MUSIC)])
        self.assertLessEqual(self.gui_requests(), 1)

    def test_generic_search_after_two_empty_searches(self):
        self.skills(named={}, other={(QUERY, MediaType.GENERIC): "other.mp3"})
        self.assertEqual(self.search(["named"]), ["other.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (QUERY, MediaType.MUSIC),
                                          (QUERY, MediaType.GENERIC)])
        self.assertLessEqual(self.gui_requests(), 1)

    def test_a_result_of_a_named_skill_is_kept_once(self):
        self.skills(named={(f"{QUERY}.named", MediaType.MUSIC): "named.mp3",
                           (QUERY, MediaType.MUSIC): "again.mp3"}, other={})
        self.assertEqual(self.search(["named", "other"]), ["named.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (f"{QUERY}.other", MediaType.MUSIC)])

    def after(self, seconds, step, *args):
        timer = Timer(seconds, step, args)
        self.addCleanup(timer.join)
        timer.start()

    def test_a_late_end_of_the_first_search_does_not_end_the_second(self):
        """The skill also ends the search of another request. OCPQuery handles
        each end 0.5 seconds after it, here in the second search, before a
        skill has started that one."""
        def named(message):
            self.reply(message, "skill.search_start", "named")
            self.reply(message, "query.response", "named", results=[],
                       phrase=message.data["phrase"], searching=False)
            for delay in (0, 0.4):
                self.after(delay, self.reply, message, "skill.search_end", "named")

        def slow(message):
            self.reply(message, "skill.search_start", "other")
            self.reply(message, "query.response", "other", searching=False,
                       phrase=message.data["phrase"],
                       results=[{"uri": "other.mp3", "match_confidence": 50}])
            self.reply(message, "skill.search_end", "other")

        self.bus.on(f"{QUERY}.named", named)
        self.bus.on(QUERY, lambda m: self.after(0.8, slow, m))
        self.assertEqual(self.search(["named"]), ["other.mp3"])
        self.assertEqual(self.queries(), [(f"{QUERY}.named", MediaType.MUSIC),
                                          (QUERY, MediaType.MUSIC)])
