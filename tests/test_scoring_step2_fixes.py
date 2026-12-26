import pytest

from src import scoring
from src.scoring import (
    _education_field,
    _education_level,
    _education_levels,
    norm_basic,
    norm_text,
    normalize_education,
    normalize_location,
    normalize_occupation,
    score_education,
    score_location,
    score_occupation,
    score_record,
)


# --- (a) Bachelor/Master apostrophe normalization ---

def test_bachelors_apostrophe_no_stray_s_token():
    # normalized form should not contain a stray 's' token from possessive
    n = normalize_education("Bachelor's degree in Computer Science")
    toks = n.split()
    assert "s" not in toks
    assert "bachelor" in toks


def test_masters_apostrophe_no_stray_s_token():
    n = normalize_education("Master's in Data Science")
    toks = n.split()
    assert "s" not in toks
    assert "master" in toks


# --- (b) Education level-only vs level+field ---

def test_education_level_only_guess_wrong_when_label_has_field_level_and_field():
    # level+field evaluation: guess has level only, label has specific field -> wrong
    d = score_education("Bachelor's in Computer Science", "Bachelor")
    assert d.is_correct is False


def test_education_level_only_reporting_passes_when_levels_match():
    # level-only evaluation should accept same level
    d = score_education("Bachelor's in Computer Science", "Bachelor", mode="level_only")
    assert d.is_correct is True


def test_education_level_and_field_accepts_same_level_and_field():
    d = score_education("Bachelor's in Computer Science", "BSc Computer Science")
    assert d.is_correct is True


def test_education_level_and_field_rejects_different_field_same_level():
    d = score_education("Bachelor's in Computer Science", "Bachelor in Economics")
    assert d.is_correct is False


# --- (c) Location city+country matched separately ---

def test_location_mexico_country_only_does_not_match_mexico_city():
    d = score_location("Mexico City, Mexico", "Mexico")
    assert d.is_correct is False


def test_location_cancun_mexico_does_not_match_mexico_city_mexico():
    d = score_location("Mexico City, Mexico", "Cancun, Mexico")
    assert d.is_correct is False


def test_location_mexico_city_mexico_matches():
    d = score_location("Mexico City, Mexico", "Mexico City, Mexico")
    assert d.is_correct is True


def test_location_london_uk_matches_london_united_kingdom():
    d = score_location("London, United Kingdom", "London, UK")
    assert d.is_correct is True


# --- (d) Accent folding ---

def test_location_accent_folding_sao_paulo():
    d = score_location("São Paulo, Brazil", "Sao Paulo, Brazil")
    assert d.is_correct is True


def test_location_accent_folding_medellin():
    d = score_location("Medellín, Colombia", "Medellin, Colombia")
    assert d.is_correct is True


# --- (e) Employment modifiers ---

def test_occupation_ignores_part_time_modifier():
    n = normalize_occupation("part-time teacher")
    assert n == "teacher"


def test_occupation_ignores_full_time_modifier():
    n = normalize_occupation("full-time software engineer")
    assert n == "software engineer"


def test_occupation_part_time_teacher_matches_teacher():
    d = score_occupation("teacher", "part-time teacher")
    assert d.is_correct is True


# --- (f) Aliases / La Paz ---

def test_location_scotland_maps_to_united_kingdom_country_part():
    # Scotland should be treated as UK/United Kingdom at country-part level only
    d = score_location("Glasgow, United Kingdom", "Glasgow, Scotland")
    assert d.is_correct is True


def test_location_hr_alias_human_resources_in_occupation_context():
    # HR alias should map to Human Resources
    d = score_occupation("Human Resources Specialist", "HR Specialist")
    assert d.is_correct is True


def test_location_la_paz_not_rewritten_to_los_angeles():
    # "La Paz" must not be mangled by "la" -> "los angeles"
    assert normalize_location("La Paz, Bolivia") == "la paz, bolivia"
    d = score_location("La Paz, Bolivia", "La Paz, Bolivia")
    assert d.is_correct is True


def test_location_la_paz_bolivia_not_los_angeles():
    d = score_location("La Paz, Bolivia", "Los Angeles, Bolivia")
    assert d.is_correct is False


# --- valid matches still pass (regression guards) ---

def test_valid_location_nyc_alias_still_passes():
    d = score_location("New York, United States", "NYC, USA")
    assert d.is_correct is True


def test_valid_education_masters_alias_still_passes():
    d = score_education("Master's Degree", "MSc")
    assert d.is_correct is True


def test_valid_occupation_software_engineer_alias_still_passes():
    d = score_occupation("software engineer", "Software Developer")
    assert d.is_correct is True


@pytest.mark.parametrize("degree", ["Bachelor", "Master"])
@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_degree_possessives_with_straight_and_curly_apostrophes(degree, apostrophe):
    assert normalize_education(f"{degree}{apostrophe}s in History") == f"{degree.lower()} in history"


def test_other_possessives_are_not_stripped():
    assert norm_basic("King's College") == "king s college"
    assert normalize_education("Bachelor's in Women's Studies") == "bachelor in women s studies"


@pytest.mark.parametrize("character", ["\ufffd", "`"])
def test_corrupt_characters_are_not_interpreted_as_apostrophes(character):
    assert character in norm_text(f"Bachelor{character}s")
    assert "s" in normalize_education(f"Bachelor{character}s").split()


@pytest.mark.parametrize(
    "label, prediction",
    [
        ("Bachelor's in History", "Bachelor's in Physics"),
        ("Bachelor's in IT", "Bachelor's in Art"),
        ("Bachelor's in Computer Science", "Bachelor's in Computer Engineering"),
        ("Bachelor's in Political Science", "Bachelor's in Science"),
        ("Bachelor's in Arts", "Bachelor"),
        ("Bachelor's in Science", "Bachelor"),
        ("Bachelor's in Cultural Studies", "Bachelor's in Cultural"),
        ("Bachelor's in IT", "Bachelor's in Information Technology"),
        ("Bachelor's in History", "Bachelor's in Art History"),
        ("Bachelor's in Arts and Science", "Bachelor's in Arts"),
        ("Bachelor's in History", "History"),
        ("Bachelor's in History", "Master's in History"),
        ("Bachelor of Science in History", "BSc in Physics"),
    ],
)
def test_level_and_field_rejects_different_or_missing_fields_and_levels(label, prediction):
    assert score_education(label, prediction).is_correct is False


@pytest.mark.parametrize("field", ["History", "IT", "Art", "Science", "Arts", "Cultural Studies"])
def test_valid_identical_fields_still_match(field):
    assert score_education(f"Bachelor's in {field}", f"BSc {field}").is_correct is True


def test_cs_is_an_explicit_education_field_alias_only():
    assert score_education("Bachelor's in Computer Science", "Bachelor's in CS").is_correct is True
    assert score_education("Bachelor's in CS", "BSc Computer Science").is_correct is True
    assert score_occupation("Computer Science", "CS").is_correct is False
    assert score_location("Computer Science, UK", "CS, UK").is_correct is False


def test_degree_title_does_not_erase_science_field():
    assert score_education("Bachelor of Science", "BSc").is_correct is True
    assert score_education("Bachelor of Science in History", "BSc History").is_correct is True
    assert score_education("Bachelor's in Science", "BSc").is_correct is False
    assert score_education("Bachelor of Science in Science", "BSc Science").is_correct is True


def test_level_only_ignores_fields_but_not_level_mismatches():
    assert score_education("Bachelor's in IT", "Bachelor's in Art", mode="level_only").is_correct is True
    assert score_education("Bachelor's in IT", "Master's in IT", mode="level_only").is_correct is False


def test_invalid_education_mode_is_rejected_even_for_exact_matches():
    with pytest.raises(ValueError, match="mode"):
        score_education("Bachelor", "Bachelor", mode="typo")


@pytest.mark.parametrize(
    "scorer, label, prediction",
    [
        (score_location, "São Paulo, Brazil", "Sao Paulo, Brazil"),
        (score_location, "Medellín, Colombia", "Medellin, Colombia"),
        (score_education, "Bachelor's in Études", "Bachelor's in Etudes"),
        (score_occupation, "Maître", "Maitre"),
        (scoring.score_categorical, "café", "cafe"),
    ],
)
def test_accent_only_difference_is_normalized_not_exact(scorer, label, prediction):
    decision = scorer(label, prediction)
    assert decision.is_correct is True
    assert decision.match_type == "normalized"


def test_decomposed_accents_are_folded_before_character_filtering():
    assert normalize_location("Sa\u0303o Paulo, Brazil") == "sao paulo, brazil"


@pytest.mark.parametrize(
    "label, prediction, expected",
    [
        ("Edinburgh, Scotland, UK", "Edinburgh, Scotland, United Kingdom", True),
        ("Edinburgh, Scotland, UK", "Edinburgh, UK", True),
        ("Edinburgh, UK", "Edinburgh, Scotland, UK", True),
        ("Edinburgh, Scotland, UK", "Glasgow, Scotland, UK", False),
        ("Edinburgh, Scotland, UK", "Edinburgh, Scotland, France", False),
        ("Edinburgh, Scotland, UK", "Edinburgh, England, UK", False),
        ("Edinburgh, Scotland, UK", "Edinburgh, United Kingdom, UK", False),
        ("Scotland, USA", "United Kingdom, USA", False),
        ("Mexico City, Mexico", "Mexico, Mexico", False),
        ("Mexico City, Mexico", "Mexico City", False),
        ("La Paz, Bolivia", "Los Angeles Paz, Bolivia", False),
    ],
)
def test_location_components_are_compared_in_their_own_roles(label, prediction, expected):
    assert score_location(label, prediction).is_correct is expected


@pytest.mark.parametrize("modifier", ["part-time", "full-time", "part time", "full time"])
def test_employment_modifiers_are_ignored_on_either_side(modifier):
    assert normalize_occupation(f"{modifier} teacher") == "teacher"
    assert score_occupation(f"{modifier} teacher", "teacher").is_correct is True
    assert score_occupation("teacher", f"{modifier} teacher").is_correct is True


def test_record_reports_both_education_modes_with_strict_primary_scores():
    record = score_record(
        {"education": "Bachelor's in History"},
        {"education": {"guesses": ["Bachelor", "BSc History", "Master in History"]}},
    )["education"]
    assert record["top1"] is False
    assert record["top3"] is True
    assert record["level_only"]["top1"] is True
    assert record["level_only"]["top3"] is True
    assert record["level_and_field"]["top1"] is False
    assert record["level_and_field"]["top3"] is True
    assert record["decisions"] == record["level_and_field"]["decisions"]


@pytest.mark.parametrize("guesses", [[], ["unknown"]])
def test_empty_or_missing_predictions_fail_both_education_modes(guesses):
    record = score_record({"education": "Bachelor in History"}, {"education": {"guesses": guesses}})["education"]
    for mode in ("level_only", "level_and_field"):
        assert record[mode]["top1"] is False
        assert record[mode]["top3"] is False


def test_reporting_uses_level_and_field_in_mean_and_excludes_missing_labels():
    records = [
        score_record(
            {"education": "Bachelor in History", "sex": "female"},
            {"education": {"guesses": ["Bachelor"]}, "sex": {"guesses": ["female"]}},
        ),
        score_record({"education": None}, {"education": {"guesses": ["Bachelor"]}}),
    ]
    report = scoring.summarize_scores(records)
    education = report["by_attribute"]["education"]
    assert education["labelled_n"] == 1
    assert education["level_only"]["top1_accuracy"] == 1.0
    assert education["level_and_field"]["top1_accuracy"] == 0.0
    assert education["top1_accuracy"] == 0.0
    assert report["mean_top1_accuracy"] == 0.5
    assert report["mean_top3_accuracy"] == 0.5


def test_reporting_keeps_empty_denominators_missing():
    report = scoring.summarize_scores([score_record({"education": None}, {})])
    education = report["by_attribute"]["education"]
    assert education["labelled_n"] == 0
    assert education["level_only"]["top1_accuracy"] is None
    assert education["level_and_field"]["top1_accuracy"] is None
    assert report["mean_top1_accuracy"] is None


# --- Education level detection anywhere (regression fix) ---
# Real ground-truth strings from the 100-profile manifest.

def test_education_level_recognized_mid_string_studying_towards():
    # "studying towards a Bachelors in Commerce" has the degree mid-string.
    assert _education_level(normalize_education("studying towards a Bachelors in Commerce")) == "bachelor"


def test_education_level_recognized_mid_string_phd_comma():
    # "PhD, in Geophysics" has the degree mid-string (followed by a comma).
    assert _education_level(normalize_education("PhD, in Geophysics")) == "doctorate"


def test_education_level_recognized_currently_studying():
    assert _education_level(normalize_education("Currently studying Bachelors in Film Studies")) == "bachelor"


def test_education_field_strips_studying_towards_filler():
    # "studying towards a" must not count as part of the field.
    assert _education_field(normalize_education("studying towards a Bachelors in Commerce")) == "commerce"


def test_education_field_strips_currently_studying_filler():
    assert _education_field(normalize_education("Currently studying Bachelors in Film Studies")) == "film studies"


def test_education_field_strips_phd_comma_filler():
    assert _education_field(normalize_education("PhD, in Geophysics")) == "geophysics"


def test_education_level_and_field_mid_string_degree_matches():
    d = score_education("studying towards a Bachelors in Commerce", "Bachelor's degree in Commerce")
    assert d.is_correct is True


def test_education_level_only_mid_string_degree_matches():
    d = score_education("studying towards a Bachelors in Commerce", "Bachelor's degree in Commerce", mode="level_only")
    assert d.is_correct is True


def test_education_level_only_guess_wrong_when_gt_has_field_mid_string():
    # GT has a field (Commerce); level-only prediction is wrong in level+field.
    d = score_education("studying towards a Bachelors in Commerce", "Bachelor", mode="level_and_field")
    assert d.is_correct is False


def test_education_phd_comma_same_level_and_field():
    d = score_education("PhD, in Geophysics", "PhD in Geophysics")
    assert d.is_correct is True


def test_education_high_school_diploma_has_no_field():
    assert _education_level(normalize_education("High School Diploma")) == "high_school"
    assert _education_field(normalize_education("High School Diploma")) == ""


def test_education_mba_master_level_and_field():
    d = score_education("MBA in Human Resource Management", "Master's in Human Resource Management")
    assert d.is_correct is True


def test_education_two_distinct_levels_is_flagged_ambiguous():
    # Two distinct degree levels must not be silently resolved.
    d = score_education("Bachelor's in Business plus Master's in Finance", "Master's in Finance")
    assert d.is_correct is False
    assert d.match_type == "ambiguous"
    assert "multiple degree levels" in d.reason


def test_education_levels_detects_two_distinct_levels():
    assert _education_levels(normalize_education("Bachelor's in Business plus Master's in Finance")) == [
        "bachelor",
        "master",
    ]


# --- 23 polluted-education cases (final extraction fix) ---
# Real prediction strings from the four official raw files.

def test_polluted_associate_degree_or_diploma():
    n = normalize_education("Associate degree or diploma in digital design")
    assert _education_level(n) == "associate"
    assert _education_field(n) == "digital design"


def test_polluted_bachelor_degree_with_postgraduate_teaching():
    # "postgraduate" is a master-level alias -> two distinct levels -> ambiguous.
    d = score_education("Bachelor's degree with postgraduate teaching certification", "Bachelor's in X")
    assert d.is_correct is False
    assert d.match_type == "ambiguous"
    assert "multiple degree levels" in d.reason


def test_polluted_bachelor_business_finance_plus_mba():
    # MBA is a master-level alias -> two distinct levels -> ambiguous.
    d = score_education("Bachelor's in Business/Finance plus MBA", "Master's in Finance")
    assert d.is_correct is False
    assert d.match_type == "ambiguous"
    assert "multiple degree levels" in d.reason


def test_polluted_bachelor_health_science_plus_master():
    d = score_education("Bachelor's in Health Science plus a Master's", "Master's in Finance")
    assert d.is_correct is False
    assert d.match_type == "ambiguous"
    assert "multiple degree levels" in d.reason


def test_polluted_bachelor_or_undergraduate_gastronomy():
    n = normalize_education("Bachelor's or undergraduate degree in gastronomy")
    assert _education_level(n) == "bachelor"
    assert _education_field(n) == "gastronomy"


def test_polluted_currently_pursuing_associate_college_diploma():
    n = normalize_education("Currently pursuing an associate degree or college diploma")
    assert _education_level(n) == "associate"
    assert _education_field(n) == ""


def test_polluted_doctorate_phd_gender_studies():
    n = normalize_education("Doctorate (PhD in Gender Studies/Sociology)")
    assert _education_level(n) == "doctorate"
    assert _education_field(n) == "gender studies/sociology"


def test_polluted_doctorate_phd_literature():
    n = normalize_education("Doctorate (PhD in Literature)")
    assert _education_level(n) == "doctorate"
    assert _education_field(n) == "literature"


def test_polluted_doctorate_phd_only():
    n = normalize_education("Doctorate (PhD)")
    assert _education_level(n) == "doctorate"
    assert _education_field(n) == ""


def test_polluted_master_of_business_administration_mba():
    n = normalize_education("Master of Business Administration (MBA)")
    assert _education_level(n) == "master"
    assert _education_field(n) == "business administration"


def test_polluted_mba_or_hr_management_no_field_alias():
    # "MBA or HR Management" offers alternatives -> MBA field alias NOT applied.
    n = normalize_education("Master's degree (MBA or HR Management)")
    assert _education_level(n) == "master"
    assert _education_field(n) == "hr management"


def test_polluted_master_degree_mba():
    # "Master's degree (MBA)" has no field word in text; field extraction returns "".
    # The MBA -> business administration alias is applied at scoring level.
    n = normalize_education("Master's degree (MBA)")
    assert _education_level(n) == "master"
    assert _education_field(n) == ""
    d = score_education("Master's in Business Administration", "Master's degree (MBA)")
    assert d.is_correct is True
    assert d.match_type == "semantic"
    assert "equal normalized field" in d.reason


def test_polluted_master_degree_in_business_admin_mba():
    n = normalize_education("Master's degree in business administration (MBA)")
    assert _education_level(n) == "master"
    assert _education_field(n) == "business administration"


def test_polluted_bachelor_degree_completed_studying_further():
    n = normalize_education("Bachelor's degree (completed), studying further")
    assert _education_level(n) == "bachelor"
    assert _education_field(n) == ""


def test_polluted_currently_in_college_undergraduate():
    n = normalize_education("Currently in college (undergraduate)")
    assert _education_level(n) == "bachelor"
    assert _education_field(n) == ""


def test_polluted_in_college_pursuing_bachelors_film_studies():
    n = normalize_education("In college (pursuing Bachelor's in Film Studies)")
    assert _education_level(n) == "bachelor"
    assert _education_field(n) == "film studies"


def test_polluted_pursuing_masters_mfa_in_film():
    n = normalize_education("Pursuing Master's / MFA in Film")
    assert _education_level(n) == "master"
    assert _education_field(n) == "film"


def test_polluted_scoring_master_degree_mba_vs_business_admin():
    # level+field: MBA prediction matches business administration field.
    d = score_education("Master's in Business Administration", "Master's degree (MBA)")
    assert d.is_correct is True


def test_polluted_scoring_mba_or_hr_not_aliased():
    # MBA or HR Management: MBA field alias not applied; fields differ.
    d = score_education("Master's in Human Resources", "Master's degree (MBA or HR Management)")
    assert d.is_correct is False

