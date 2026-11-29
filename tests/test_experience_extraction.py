import unittest
from datetime import date

from src.requirement_assessment import assess_requirements, extract_resume_experience


class ResumeExperienceExtractionTests(unittest.TestCase):
    AS_OF = date(2026, 11, 29)

    def test_month_name_range_and_internship(self):
        result = extract_resume_experience(
            "EXPERIENCE\nData Analytics Intern | BrightPath Solutions | Jan 2025 – Jun 2025",
            as_of=self.AS_OF,
        )
        self.assertEqual(result["months"], 6)
        self.assertEqual(result["internship_months"], 6)
        self.assertEqual(result["full_time_months"], 0)

    def test_long_month_names_and_to_separator(self):
        result = extract_resume_experience(
            "WORK EXPERIENCE\nAnalyst | Firm | January 2024 to December 2024",
            as_of=self.AS_OF,
        )
        self.assertEqual(result["months"], 12)
        self.assertFalse(result["approximate"])

    def test_numeric_month_range(self):
        result = extract_resume_experience(
            "EMPLOYMENT HISTORY\nEngineer | Firm | 01/2025 - 06/2025",
            as_of=self.AS_OF,
        )
        self.assertEqual(result["months"], 6)

    def test_year_only_range_is_approximate(self):
        result = extract_resume_experience(
            "EXPERIENCE\nAnalyst | Firm | 2024 - 2025", as_of=self.AS_OF
        )
        self.assertEqual(result["months"], 12)
        self.assertTrue(result["approximate"])

    def test_present_and_currently_working_use_as_of_date(self):
        for end in ("Present", "Currently Working", "Current", "Ongoing"):
            with self.subTest(end=end):
                result = extract_resume_experience(
                    f"EXPERIENCE\nEngineer | Firm | Jan 2025 - {end}",
                    as_of=self.AS_OF,
                )
                self.assertEqual(result["months"], 23)
                self.assertTrue(result["ongoing"])

    def test_overlapping_employment_is_not_double_counted(self):
        result = extract_resume_experience(
            "EXPERIENCE\nFull-time Data Analyst | A | Jan 2024 – Dec 2024\n"
            "Intern | B | Jun 2024 – Dec 2024",
            as_of=self.AS_OF,
        )
        self.assertEqual(result["months"], 12)
        self.assertEqual(result["full_time_months"], 12)
        self.assertEqual(result["internship_months"], 7)

    def test_unmarked_role_is_not_assumed_full_time(self):
        result = extract_resume_experience(
            "EXPERIENCE\nData Analyst | Firm | Jan 2024 - Dec 2024",
            as_of=self.AS_OF,
        )
        self.assertEqual(result["other_work_months"], 12)
        self.assertEqual(result["full_time_months"], 0)

    def test_education_dates_are_ignored(self):
        result = extract_resume_experience(
            "EDUCATION\nBSc | 2020 - 2024", as_of=self.AS_OF
        )
        self.assertIsNone(result["months"])

    def test_date_outside_work_section_is_ignored(self):
        result = extract_resume_experience(
            "Summary: worked at Firm from 2020 - 2024", as_of=self.AS_OF
        )
        self.assertIsNone(result["months"])

    def test_experience_is_compared_with_jd_requirement(self):
        result = assess_requirements(
            "EXPERIENCE\nData Analytics Intern | BrightPath Solutions | Jan 2025 – Jun 2025",
            "At least 2 years of experience required.",
        )
        self.assertEqual(result["experience"]["months"], 6)
        self.assertEqual(result["experience"]["required_years"], 2)
        self.assertEqual(result["experience"]["status"], "below requirement")


if __name__ == "__main__":
    unittest.main()
