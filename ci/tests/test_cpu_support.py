import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "cpu_support.py"
LINUX = "x86_64-unknown-linux-gnu"
# The CPU line of /proc/cpuinfo on the runner's AMD EPYC 7452 (Zen 2).
EPYC_7452 = (
    "model name\t: AMD EPYC 7452 32-Core Processor\n"
    "flags\t\t: "
    "fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr "
    "sse sse2 ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp lm constant_tsc rep_good nopl "
    "xtopology nonstop_tsc cpuid extd_apicid aperfmperf rapl pni pclmulqdq monitor ssse3 fma "
    "cx16 sse4_1 sse4_2 movbe popcnt aes xsave avx f16c rdrand lahf_lm cmp_legacy svm extapic "
    "cr8_legacy abm sse4a misalignsse 3dnowprefetch osvw ibs skinit wdt tce topoext perfctr_core "
    "perfctr_nb bpext perfctr_llc mwaitx cpb cat_l3 cdp_l3 hw_pstate ssbd mba ibrs ibpb stibp "
    "vmmcall fsgsbase bmi1 avx2 smep bmi2 cqm rdt_a rdseed adx smap clflushopt clwb sha_ni "
    "xsaveopt xsavec xgetbv1 xsaves cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local clzero "
    "irperf xsaveerptr rdpru wbnoinvd arat npt lbrv svm_lock nrip_save tsc_scale vmcb_clean "
    "flushbyasid decodeassists pausefilter pfthreshold avic v_vmsave_vmload vgif v_spec_ctrl "
    "umip rdpid overflow_recov succor smca sev sev_es\n"
)


@unittest.skipUnless(shutil.which("rustc"), "needs the CI image's rustc")
class RunnerSupportTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(MODULE.parent))
        self.addCleanup(lambda: sys.path.remove(str(MODULE.parent)))
        spec = importlib.util.spec_from_file_location("cpu_support", MODULE)
        self.support = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.support)
        import release_assets
        self.variants = [variant.cpu for variant in release_assets.VARIANTS]

    def test_zen2_runner_runs_every_package_but_the_zen3_and_zen4_builds(self):
        # A rustc feature that cpuinfo spells differently and is not mapped would
        # silently stop the runner from executing packages it can run.
        with tempfile.NamedTemporaryFile("w", suffix="cpuinfo") as cpuinfo:
            cpuinfo.write(EPYC_7452)
            cpuinfo.flush()
            flags = self.support.host_flags(Path(cpuinfo.name))
        skipped = {cpu for cpu in self.variants if self.support.missing_features(cpu, LINUX, flags)}
        self.assertEqual(skipped, {"znver3", "znver4"})


if __name__ == "__main__":
    unittest.main()
