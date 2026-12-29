from grammatron.tests.common import *
from datetime import timedelta

class TimeDeltaTestCase(TestCase):
    def test_tostr(self):
        v = timedelta(hours=2, minutes=12, seconds=3)
        self.assertEqual(
            'seven thousand, nine hundred and twenty-three seconds',
            TimedeltaDub(False, False, True).to_str(v)
        )

        self.assertEqual(
            'one hundred and thirty-two minutes',
            TimedeltaDub(False, True, False).to_str(v)
        )

        self.assertEqual(
            'one hundred and thirty-two minutes and three seconds',
            TimedeltaDub(False,True, True).to_str(v)
        )

        self.assertEqual(
            'two hours',
            TimedeltaDub(True, False, False).to_str(v)
        )

        self.assertRaises(Exception, lambda: TimedeltaDub(True, False, True))

        self.assertEqual('two hours and twelve minutes', TimedeltaDub(True, True, False).to_str(v))

        self.assertEqual('two hours, twelve minutes and three seconds', TimedeltaDub(True, True, True).to_str(v))

        self.assertEqual("five hours", TimedeltaDub().to_str(timedelta(hours=5)))

    def test_integral(self):
        run_regex_integration_test(
            self,
            TimedeltaDub(),
            [
                timedelta(seconds=3),
                timedelta(minutes=3, seconds=59),
                timedelta(minutes=5),
                timedelta(hours=4, seconds=3),
                timedelta(hours=7)
            ]
        )

    def test_random_values(self):
        dub = TimedeltaDub(True, True, False)
        said = [dub.to_str(value) for value in dub.generate_random_values(100)]
        self.assertFalse(any('second' in text for text in said))
        for expected in ({'hour'}, {'minute'}, {'hour', 'minute'}):
            self.assertTrue(any({unit for unit in ('hour', 'minute') if unit in text} == expected for text in said), expected)
