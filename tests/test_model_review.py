"""Setup > Model page: the verdict, its fix order and the checks (pipeline_overview.model_review)."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pipeline_overview as po  # noqa: E402
from pipeline_overview import Block, model_review  # noqa: E402


def _pipeline(units='reflectance', session=False):
    classifier = SimpleNamespace(input_units=units, input_units_declared=True, session=session,
                                 path='rf_coco_model.joblib', category_names={1: 'leaf', 2: 'bg'})
    return SimpleNamespace(classifier=classifier, effective_steps=lambda: {'flatfield': False})


def _blocks(model_state='error', sensor_state='ok', sensor_note=''):
    sensor = Block('sensor', 'Sensor', sensor_state, rows=[('Peak signal', '1 % of full scale')], note=sensor_note)
    refl = Block('reflectance', 'Reflectance', 'error', line1='not calibrated')
    model = Block('model', 'Model', model_state, line1='rf_coco_model.joblib',
                  rows=[('Model', 'rf_coco_model.joblib'), ('Expects', 'reflectance'), ('Receives', 'Counts'),
                        ('Bands', 'by wavelength: 30 bands 741.7-807.6 nm'), ('Classes', 'leaf, bg')])
    return [sensor, refl, model]


def test_counts_into_a_reflectance_model_with_weak_light_fixes_the_light_first(monkeypatch):
    monkeypatch.setattr(po, 'flatfield_state', lambda p: None)
    low = 'Peak signal is 1 % of full scale: the spectra are mostly noise.'
    review = model_review(_pipeline(), _blocks(sensor_state='warn', sensor_note=low), bands_inside=True)
    assert review.state == 'error' and "can't run" in review.title and 'counts' in review.title
    assert [a for a, _ in review.actions] == ['sensor', 'reflectance', 'train']
    assert review.detail.startswith('Fix the light first')
    checks = {name: state for name, _, state in review.checks}
    assert checks == {'Units': 'error', 'Signal': 'warn', 'Reflectance': 'error', 'Bands': 'ok',
                      'Training spectra': 'off'}
    assert dict(review.card)['Source'] == 'model file'


def test_matching_input_is_ready_and_still_offers_train(monkeypatch):
    monkeypatch.setattr(po, 'flatfield_state', lambda p: None)
    review = model_review(_pipeline('counts', session=True), _blocks(model_state='ok'), bands_inside=True,
                          has_training=True)
    assert review.state == 'ok' and review.title.startswith('Model ready')
    assert [a for a, _ in review.actions] == ['train']
    assert review.session and 'quick model' in dict(review.card)['Type']


def test_bands_outside_the_input_block_the_model(monkeypatch):
    monkeypatch.setattr(po, 'flatfield_state', lambda p: None)
    review = model_review(_pipeline('counts'), _blocks(model_state='ok'), bands_inside=False)
    assert review.state == 'error' and 'bands' in review.title
    assert dict((n, s) for n, _, s in review.checks)['Bands'] == 'error'


def test_tiles_and_the_model_pipeline_come_from_the_package_chain(monkeypatch):
    monkeypatch.setattr(po, 'flatfield_state', lambda p: None)
    pipeline = _pipeline()
    pipeline.classifier.package = SimpleNamespace(
        algorithm='MLC', chain='reflectance 12 bands -> SNV -> 6 bands -> StandardScaler -> MLC 2 classes')
    low = 'Peak signal is 1 % of full scale: the spectra are mostly noise.'
    review = model_review(pipeline, _blocks(sensor_state='warn', sensor_note=low), bands_inside=True)
    tiles = {key: (value, state) for key, _, value, _, state in review.tiles}
    assert tiles['input'] == ('Counts', 'error') and tiles['bands'] == ('30 / 30', 'ok')
    assert tiles['range'][0] == '742 – 808 nm' and tiles['prep'][0] == 'SNV → StandardScaler'
    assert tiles['classes'][0] == '2 classes' and tiles['signal'] == ('1 %', 'warn')
    assert review.steps == [('Input', '12 bands, reflectance'), ('SNV', 'spectral normalisation'),
                            ('Band selection', '6 bands'), ('StandardScaler', 'scaling'), ('MLC', '2 classes')]
    assert review.subtitle == 'MLC · 2 classes'
