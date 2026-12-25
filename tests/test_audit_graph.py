from evoformer import graph_seed, audit_manifest, spec_sha256

def test_graph_audit_has_typed_dependencies_without_data():
    spec=graph_seed()
    report=audit_manifest(spec,n_samples=80,seed=14)
    assert report['spec_sha256']==spec_sha256(spec)==spec.fingerprint()
    assert report['schema_version']=='0.6'
    assert report['design']['shared_graph']
    assert report['nodes'][-1]['parents']==['base0','base1']
    assert 'data_not_embedded' in report['data_context']
