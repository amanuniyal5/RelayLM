from relaylm.gpu import arch_supported, device_tag_from_name


def test_device_tags_match_golden_file_names():
    assert device_tag_from_name("NVIDIA GeForce RTX 2080 Ti") == "rtx-2080-ti"
    assert device_tag_from_name("NVIDIA GeForce GTX 1080 Ti") == "gtx-1080-ti"
    assert device_tag_from_name("Tesla V100-SXM2-32GB") == "tesla-v100-sxm2-32gb"

# torch 2.4.1+cu118, as reported on Ada
CU118 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_37", "sm_90"]


def test_ada_gpus_supported():
    assert arch_supported(6, 1, CU118)   # GTX 1080 Ti runs sm_60 code
    assert arch_supported(7, 5, CU118)   # RTX 2080 Ti


def test_newer_minor_needed_is_not_enough():
    assert not arch_supported(6, 1, ["sm_62"])


def test_other_major_not_supported_without_ptx():
    assert not arch_supported(8, 9, ["sm_75"])
    assert arch_supported(8, 9, ["sm_75", "compute_75"])
