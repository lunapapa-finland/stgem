from stgem.limit import WallTime, TestCount
from stgem.sut import as_SystemUnderTest
from stgem.task import generate_tests_offline, generate_critical_tests
from stgem.testgenerator.random import RandomGenerator
from stgem.testgenerator.random.model import LHS
from stgem.testsuitegenerator import run, OfflineTestGeneration


def test_offline_test_generation(f1):
    tester = OfflineTestGeneration(
        sut=as_SystemUnderTest(f1),
        limit=TestCount(20),
        generator=RandomGenerator())
    results = run(tester)


def test_offline_test_generation2(f1):
    tester = OfflineTestGeneration(
        generator=RandomGenerator(models=LHS({"samples": 20})),
        sut=as_SystemUnderTest(f1),
        limit=TestCount(20))
    results = run(tester)


def test_offline_test_generation3(f1):
    generate_tests_offline(f1, limit=20, generator="Uniform")
    generate_tests_offline(f1, limit=20, generator="LHS")
    generate_tests_offline(f1, limit=WallTime(2), generator="Halton")


def test_offline_test_generation4(f1):
    # first train a wogan generator online
    critical_tests, all_tests, tester = generate_critical_tests(f1, "result>0", limit=TestCount(10), generator="WOGAN")
    # then use trained wogan offline
    trained_wogan = tester.exploit_generator
    generate_tests_offline(f1, limit=20, generator=trained_wogan)
