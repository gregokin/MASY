"""Native authoring integration, explicit opt-in and old-source compatibility."""
import builtins
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from masy.gui import native_child
from masy.gui.documents import render_edits, template


class CurrentPlanarMetadataTests(unittest.TestCase):
    def test_slope_and_comsalt_errors_name_the_owning_document(self):
        self.assertEqual(native_child.native_error_fields('regional_slope.runtime.enabled=False is refused'),
                         ['slope.yaml.regional_slope.runtime.enabled'])
        self.assertEqual(native_child.native_error_fields('comsalt_mean_profile.seed must be an integer'),
                         ['model.yaml.comsalt_mean_profile.seed'])

    def test_new_source_detrending_diagnostic_links_actual_slope_controls(self):
        message = 'fixed_base.planar: boundary_y is periodic; explicit aerodynamic detrending requires regional_slope.enabled: True'
        result = native_child.explained_finding('error', 'case.yaml', message)
        self.assertEqual(result['message'], message)
        self.assertIn('slope.yaml.regional_slope', result['related_fields'])
        self.assertNotIn('This MAPLE version refuses', result['explanation'])

    def test_short_periodic_refusal_uses_actual_source_capability(self):
        message = 'fixed_base.planar: boundary_y is periodic but the planar base changes elevation'
        with mock.patch.object(native_child, 'planar_periodic_metadata', return_value={'available': True}):
            result = native_child.explained_finding('error', 'case.yaml', message)
        self.assertIn('slope.yaml.regional_slope', result['related_fields'])
        self.assertNotIn('This MAPLE version refuses', result['explanation'])
        with mock.patch.object(native_child, 'planar_periodic_metadata', return_value={'available': False}):
            old = native_child.explained_finding('error', 'case.yaml', message)
        self.assertIn('This MAPLE version refuses', old['explanation'])

    def test_native_requirement_batch_creates_only_explicit_draft_settings(self):
        files = template('Synthetic plane', 'msl')
        edited = render_edits(files, [{'file': 'slope.yaml', 'path': ['regional_slope', 'enabled'],
                                       'value': True, 'expect': None}], 2_097_152)
        self.assertNotIn('slope.yaml', files)
        self.assertIn('enabled: true', edited['slope.yaml'])
        for name in files:
            self.assertEqual(files[name], edited[name])

    def test_unavailable_native_module_keeps_metadata_and_error_explanation_readable(self):
        real_import = builtins.__import__
        def unavailable(name, globals=None, locals=None, fromlist=(), level=0):
            if name == 'maple.core.parameters' and 'fixed_base' in fromlist:
                raise ImportError('synthetic older native source without fixed_base')
            return real_import(name, globals, locals, fromlist, level)
        with mock.patch.object(builtins, '__import__', unavailable):
            result = native_child.planar_periodic_metadata()
            finding = native_child.explained_finding('error', 'case.yaml',
                'fixed_base.planar: boundary_y is periodic and the base changes elevation')
        self.assertFalse(result['available'])
        self.assertIn('ImportError', result['reason'])
        self.assertIn('This MAPLE version refuses', finding['explanation'])


if __name__ == '__main__':
    unittest.main()
