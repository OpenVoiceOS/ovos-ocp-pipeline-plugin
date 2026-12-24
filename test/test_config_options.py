"""The documented options of the pipeline have an effect."""
import os
import tempfile
import unittest
from unittest.mock import patch

from ocp_pipeline.opm import OCPPipelineMatcher


class TestConfigOptions(unittest.TestCase):

    def _matcher(self, config):
        ocp = OCPPipelineMatcher(config=config)
        self.addCleanup(ocp.shutdown)
        return ocp

    def test_the_names_of_an_entity_csv_are_known(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bands.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("label,entity\nartist_name,Os Tubarões\nartist_name,Earth, Wind & Fire\n")
            ocp = self._matcher({"entity_csvs": [path]})
        self.assertEqual(ocp._extract_entities("play os tubarões"), {"artist_name": "os tubarões"})
        self.assertEqual(ocp._extract_entities("play earth, wind & fire"),
                         {"artist_name": "earth, wind & fire"})

    def test_a_missing_entity_csv_does_not_stop_the_pipeline(self):
        ocp = self._matcher({"entity_csvs": ["/no/such/file.csv"]})
        self.assertEqual(ocp._extract_entities("play os tubarões"), {})

    def test_the_top_level_switch_turns_the_providers_off(self):
        with patch("ocp_pipeline.opm.Configuration",
                   return_value={"media_providers": {"enabled": False}}), \
                patch("ocp_pipeline.opm.load_media_providers") as loader:
            self._matcher({})
        loader.assert_not_called()

    def test_the_block_of_the_pipeline_goes_before_the_top_level_one(self):
        with patch("ocp_pipeline.opm.Configuration",
                   return_value={"media_providers": {"enabled": False}}), \
                patch("ocp_pipeline.opm.load_media_providers", return_value={}) as loader:
            self._matcher({"media_providers": {"local": {"paths": []}}})
        loader.assert_called_once_with({"local": {"paths": []}})


if __name__ == "__main__":
    unittest.main()
