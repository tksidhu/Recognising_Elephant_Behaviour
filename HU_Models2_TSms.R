############################################################
# Models for the Human Understanding of Elephant Behaviour Study
# Owner: Tapinder Sidhu
# Created: 13/05/2026
# Updated: 10/12/2026
#
# Main research questions:
# Can participants identify valence and behaviour significanly above chance?
# Does participant group experience improve accuracy?
# Do videos improve accuracy compared with still images?
# Are negative Valence or behaviours recognised more accurately?
# Difference in participant group reported cue attention 
############################################################


rm(list = ls())

library(tidyverse)
library(lme4)
library(performance)
library(performance)
library(emmeans)


# Read in CSV file ####


fulldata <- read.csv(
  "Data/HU_FullTaskDataset.csv",
  header = TRUE,
  stringsAsFactors = FALSE,
  na.strings = c("", "NA")
)

dir.create("Data/Model_outputs", showWarnings = FALSE, recursive = TRUE)
dir.create("Figures", showWarnings = FALSE, recursive = TRUE)


# Check required variables ####


required_vars <- c(
  "Participant_ID",
  "Event_ID",
  "Group",
  "StimulusType",
  "StimulusValence",
  "BehaviourCategory",
  "SpecificBehaviour",
  "Trial_No",
  "CorrectVal",
  "CorrectBeh"
)

missing_vars <- setdiff(required_vars, names(fulldata))

if (length(missing_vars) > 0) {
  stop("Missing variables: ", paste(missing_vars, collapse = ", "))
}


# Prepare variables ####


HU_model <- fulldata %>%
  mutate(
    Participant_ID = factor(Participant_ID),
    Event_ID = factor(Event_ID),
    Trial_No = factor(Trial_No),
    
    ParticipantGroup = factor(
      Group,
      levels = c("Novice", "Live/work alongside", "Work directly with")
    ),
    
    StimulusType = factor(
      StimulusType,
      levels = c("Image", "Video")
    ),
    
    StimulusValence = factor(
      StimulusValence,
      levels = c("Neutral", "Negative")
    ),
    
    BehaviourCategory = factor(
      BehaviourCategory,
      levels = c(
        "Continue",
        "Attention",
        "Retreat",
        "Aggression"
      )
    ),
    
    SpecificBehaviour = factor(SpecificBehaviour),
    
    CorrectVal = as.numeric(CorrectVal),
    CorrectBeh = as.numeric(CorrectBeh),
    
    BehaviourChanceOffset = qlogis(0.25) # compute logit odds from proabability (no need to do for valence as logit of 0.5 / 50% chance = 0 already)
  ) %>%
  filter(
    !is.na(Participant_ID),
    !is.na(Event_ID),
    !is.na(Trial_No),
    !is.na(ParticipantGroup),
    !is.na(StimulusType),
    !is.na(StimulusValence),
    !is.na(BehaviourCategory),
    !is.na(CorrectVal),
    !is.na(CorrectBeh)
  )


# Basic checks ####


table(HU_model$ParticipantGroup)
table(HU_model$StimulusType)
table(HU_model$StimulusValence)
table(HU_model$BehaviourCategory)
table(HU_model$Trial_No)

xtabs(~ ParticipantGroup + StimulusType, data = HU_model)
xtabs(~ ParticipantGroup + StimulusValence, data = HU_model)
xtabs(~ StimulusValence + BehaviourCategory, data = HU_model)
xtabs(~ ParticipantGroup + StimulusType + StimulusValence, data = HU_model)
xtabs(~ ParticipantGroup + StimulusType + StimulusValence + BehaviourCategory, data = HU_model)

xtabs(~ CorrectVal, data = HU_model)
xtabs(~ CorrectBeh, data = HU_model)
xtabs(~ StimulusValence + CorrectVal, data = HU_model)
xtabs(~ StimulusValence + BehaviourCategory + CorrectBeh, data = HU_model)

colSums(is.na(HU_model))


# ---------------------------------------------------------
# Helper functions ####
# ---------------------------------------------------------


fit_glmm <- function(formula, data = HU_model) {
  glmer(
    formula,
    data = data,
    family = binomial(link = "logit"),
    control = glmerControl(
      optimizer = "bobyqa",
      optCtrl = list(maxfun = 1e5)
    )
  )
}

extract_lrt <- function(lrt_object, effect_name) {
  tibble(
    Effect = effect_name,
    Chisq = lrt_object$Chisq[2],
    Df = lrt_object$`Chi Df`[2],
    p_value = lrt_object$`Pr(>Chisq)`[2]
  )
}

# This helper keeps only the four real combinations in the design.
filter_observed_valence_behaviour <- function(df) {
  df %>%
    filter(
      (StimulusValence == "Neutral" & BehaviourCategory %in% c("Continue", "Attention")) |
        (StimulusValence == "Negative" & BehaviourCategory %in% c("Retreat", "Aggression"))
    )
}


# Set contrasts and reference levels ####


HU_model$ParticipantGroup <- relevel(HU_model$ParticipantGroup, ref = "Novice")
HU_model$StimulusType <- relevel(HU_model$StimulusType, ref = "Image")
HU_model$StimulusValence <- relevel(HU_model$StimulusValence, ref = "Neutral")
HU_model$BehaviourCategory <- relevel(HU_model$BehaviourCategory, ref = "Continue")

contrasts(HU_model$ParticipantGroup) <- contr.treatment(
  nlevels(HU_model$ParticipantGroup),
  base = which(levels(HU_model$ParticipantGroup) == "Novice")
)

# Novice     0 0
# Living     1 0
# Experience 0 1
# Levels: Novice Living Experience

contrasts(HU_model$StimulusType) <- contr.treatment(
  nlevels(HU_model$StimulusType),
  base = which(levels(HU_model$StimulusType) == "Image")
)

contrasts(HU_model$StimulusValence) <- contr.treatment(
  nlevels(HU_model$StimulusValence),
  base = which(levels(HU_model$StimulusValence) == "Neutral")
)

contrasts(HU_model$BehaviourCategory) <- contr.treatment(
  nlevels(HU_model$BehaviourCategory),
  base = which(levels(HU_model$BehaviourCategory) == "Continue")
)

# Continue   0 0 0
# Attention 1 0 0
# Retreat    0 1 0
# Aggression 0 0 1
# Levels: Continue Attention Retreat Aggression


# Above-chance models ####


Valence_chance_model <- fit_glmm(
  CorrectVal ~ 1 +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

summary(Valence_chance_model)

Valence_chance_summary <- tibble(
  Outcome = "Valence",
  Chance = 0.50,
  Chance_logit = qlogis(0.50),
  Estimate_logit = fixef(Valence_chance_model)[1],
  Estimate_probability = plogis(fixef(Valence_chance_model)[1])
)

write_csv(Valence_chance_summary, "Data/Valence_above_chance_summary.csv")

behaviour_chance_model <- glmer(
  CorrectBeh ~ 1 +
    offset(BehaviourChanceOffset) +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No),
  data = HU_model,
  family = binomial(link = "logit"),
  control = glmerControl(
    optimizer = "bobyqa",
    optCtrl = list(maxfun = 1e5)
  )
)

summary(behaviour_chance_model)

behaviour_chance_summary <- tibble(
  Outcome = "Behaviour",
  Chance = 0.25,
  Chance_logit = qlogis(0.25),
  Estimate_above_chance_logit = fixef(behaviour_chance_model)[1],
  Estimate_probability = plogis(
    qlogis(0.25) + fixef(behaviour_chance_model)[1]
  )
)

write_csv(behaviour_chance_summary, "Data/behaviour_above_chance_summary.csv")

saveRDS(Valence_chance_model, "Data/Model_outputs/Valence_above_chance_model.rds")
saveRDS(behaviour_chance_model, "Data/Model_outputs/behaviour_above_chance_model.rds")

capture.output(
  summary(Valence_chance_model),
  file = "Data/Model_outputs/Valence_above_chance_model_summary.txt"
)

capture.output(
  summary(behaviour_chance_model),
  file = "Data/Model_outputs/behaviour_above_chance_model_summary.txt"
)


# Get means and CIs
valchance_emm <- emmeans(Valence_chance_model,   ~ 1, type = "response")
valchance_emm
behchance_emm <- emmeans(behaviour_chance_model, ~ 1, type = "response")
behchance_emm

# raw overall success rate
mean(HU_model$CorrectVal)
mean(HU_model$CorrectBeh)

# per-participant accuracy, then mean and SD across participants
HU_model %>%
  group_by(Participant_ID) %>%
  summarise(acc = mean(CorrectVal), .groups = "drop") %>%
  summarise(mean = mean(acc), sd = sd(acc), n = n())

# per-participant accuracy, then mean and SD across participants
HU_model %>%
  group_by(Participant_ID) %>%
  summarise(acc = mean(CorrectBeh), .groups = "drop") %>%
  summarise(mean = mean(acc), sd = sd(acc), n = n())



# Valence accuracy model ####


Valence_model <- fit_glmm(
  CorrectVal ~ ParticipantGroup*StimulusType +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

summary(Valence_model)

Valence_modelfinal <- fit_glmm(
  CorrectVal ~ ParticipantGroup +
    StimulusType +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

summary(Valence_modelfinal)



# Behaviour accuracy model ####


behaviour_model <- fit_glmm(
  CorrectBeh ~ ParticipantGroup * StimulusType +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

summary(behaviour_model)

behaviour_modelfinal <- fit_glmm(
  CorrectBeh ~ ParticipantGroup +
    StimulusType +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

summary(behaviour_modelfinal)



# Model diagnostics ####


# collinearity 
check_collinearity(Valence_modelfinal)
check_collinearity(behaviour_modelfinal)

# random-effects structure and convergence
check_singularity(Valence_modelfinal);   check_convergence(Valence_modelfinal)
check_singularity(behaviour_modelfinal); check_convergence(behaviour_modelfinal)


# Save model objects and summaries ####


saveRDS(Valence_model, "Data/Model_outputs/Valence_model_interaction_nested.rds")
saveRDS(Valence_modelfinal, "Data/Model_outputs/Valence_model_final_nested.rds")
saveRDS(behaviour_model, "Data/Model_outputs/behaviour_model_interaction_nested.rds")
saveRDS(behaviour_modelfinal, "Data/Model_outputs/behaviour_model_final_nested.rds")

capture.output(
  summary(Valence_model),
  file = "Data/Model_outputs/Valence_model_interaction_nested_summary.txt"
)

capture.output(
  summary(Valence_modelfinal),
  file = "Data/Model_outputs/Valence_model_final_nested_summary.txt"
)

capture.output(
  summary(behaviour_model),
  file = "Data/Model_outputs/behaviour_model_interaction_nested_summary.txt"
)

capture.output(
  summary(behaviour_modelfinal),
  file = "Data/Model_outputs/behaviour_model_final_nested_summary.txt"
)




# Likelihood-ratio tests for Full vs null model comparisons


# Valence null model
Valence_model_null <- fit_glmm(
  CorrectVal ~ 1 +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

# Compare null vs full valence model
Valence_full_vs_null <- anova(
  Valence_model_null,
  Valence_modelfinal,
  test = "Chisq"
)

Valence_full_vs_null


# Behaviour null model
behaviour_model_null <- fit_glmm(
  CorrectBeh ~ 1 +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

# Compare null vs full behaviour model
behaviour_full_vs_null <- anova(
  behaviour_model_null,
  behaviour_modelfinal,
  test = "Chisq"
)

behaviour_full_vs_null



# Save results


full_vs_null_results <- bind_rows(
  as.data.frame(Valence_full_vs_null) %>%
    mutate(Model = "Valence"),
  as.data.frame(behaviour_full_vs_null) %>%
    mutate(Model = "Behaviour")
)

write_csv(
  full_vs_null_results,
  "Data/full_vs_null_model_comparisons.csv"
)



# Likelihood-ratio tests for each predictor ####


Valence_model_full <- Valence_modelfinal

Valence_model_no_group <- fit_glmm(
  CorrectVal ~ StimulusType +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

Valence_model_no_type <- fit_glmm(
  CorrectVal ~ ParticipantGroup +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

Valence_model_no_Valencebeh <- fit_glmm(
  CorrectVal ~ ParticipantGroup +
    StimulusType +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

Valence_LRT_table <- bind_rows(
  extract_lrt(
    anova(Valence_model_no_group, Valence_model_full, test = "Chisq"),
    "ParticipantGroup"
  ),
  extract_lrt(
    anova(Valence_model_no_type, Valence_model_full, test = "Chisq"),
    "StimulusType"
  ),
  extract_lrt(
    anova(Valence_model_no_Valencebeh, Valence_model_full, test = "Chisq"),
    "StimulusValence"
  )
)

write_csv(
  Valence_LRT_table,
  "Data/valence_model_likelihood_ratio_tests_nested.csv"
)

behaviour_model_full <- behaviour_modelfinal

behaviour_model_no_group <- fit_glmm(
  CorrectBeh ~ StimulusType +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

behaviour_model_no_type <- fit_glmm(
  CorrectBeh ~ ParticipantGroup +
    StimulusValence/BehaviourCategory +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

behaviour_model_no_Valencebeh <- fit_glmm(
  CorrectBeh ~ ParticipantGroup +
    StimulusType +
    (1 | Participant_ID) +
    (1 | Event_ID) +
    (1 | Trial_No)
)

behaviour_LRT_table <- bind_rows(
  extract_lrt(
    anova(behaviour_model_no_group, behaviour_model_full, test = "Chisq"),
    "ParticipantGroup"
  ),
  extract_lrt(
    anova(behaviour_model_no_type, behaviour_model_full, test = "Chisq"),
    "StimulusType"
  ),
  extract_lrt(
    anova(behaviour_model_no_Valencebeh, behaviour_model_full, test = "Chisq"),
    "StimulusValence/BehaviourCategory"
  )
)

write_csv(
  behaviour_LRT_table,
  "Data/behaviour_model_likelihood_ratio_tests_nested.csv"
)



# Estimated marginal means (nested reference grids) ####

# BehaviourCategory is nested within StimulusValence: only four
# combinations exist in the design (Neutral-Continue, Neutral-Attention, Negative-Retreat, Negative-Aggression). 
# This step restricts the reference grid to those four cells, so all marginal means are
# averaged on the logit scale with correctly propagated standard errors.

dir.create("DataEMMs", showWarnings = FALSE, recursive = TRUE)

val_grid <- ref_grid(
  Valence_model_full,
  nesting = list(BehaviourCategory = "StimulusValence")
)

beh_grid <- ref_grid(
  behaviour_model_full,
  nesting = list(BehaviourCategory = "StimulusValence")
)

# Sanity check: each should print 4 rows, not 8
emmeans(val_grid, ~ StimulusValence:BehaviourCategory)
emmeans(beh_grid, ~ StimulusValence:BehaviourCategory)

# ---------------------------------------------------------
# Helper: standard set of EMMs for one model ####
# ---------------------------------------------------------

emm_outputs <- function(grid) {
  cells <- emmeans(grid, ~ StimulusValence:BehaviourCategory)
  
  list(
    cells        = summary(cells, type = "response"),
    group        = emmeans(grid, pairwise ~ ParticipantGroup,
                           type = "response", adjust = "tukey"),
    type         = emmeans(grid, pairwise ~ StimulusType,
                           type = "response", adjust = "tukey"),
    valence      = emmeans(grid, pairwise ~ StimulusValence,
                           type = "response"),
    within_pairs = pairs(emmeans(grid, ~ BehaviourCategory | StimulusValence),
                         adjust = "tukey")
  )
}

val_emms <- emm_outputs(val_grid)
beh_emms <- emm_outputs(beh_grid)



# Pairwise comparisons ####

# All six pairwise comparisons among the four observed cells
# Contrasts computed on the logit scale and back-transformed

cell_pairs <- function(grid) {
  cells <- regrid( # regrid() produces an ordinary (un-nested) grid containing only the four real cells, for comparisons across valence levels
    emmeans(grid, ~ StimulusValence:BehaviourCategory),
    transform = "none"
  )
  contrast(cells, "pairwise", adjust = "mvt")
}

Valence_cell_pairs   <- cell_pairs(val_grid)
behaviour_cell_pairs <- cell_pairs(beh_grid)

nrow(as.data.frame(Valence_cell_pairs))    # expect 6
nrow(as.data.frame(behaviour_cell_pairs))  # expect 6


# Write outputs


save_emm <- function(obj, path) {
  if (is.null(obj)) {
    warning("NULL object, not written: ", path)
    return(invisible(NULL))
  }
  df <- as.data.frame(obj)
  if (nrow(df) == 0) {
    warning("Zero rows, not written: ", path)
    return(invisible(NULL))
  }
  write_csv(df, path)
  message("Wrote ", path, " (", nrow(df), " rows)")
}

# Valence model
save_emm(val_emms$cells,
         "DataEMMs/Valence_emmeans_observed_valence_by_behaviour_category.csv")
save_emm(val_emms$group$emmeans,
         "DataEMMs/Valence_emmeans_participant_group.csv")
save_emm(val_emms$group$contrasts,
         "DataEMMs/Valence_pairwise_participant_group.csv")
save_emm(val_emms$type$emmeans,
         "DataEMMs/Valence_emmeans_stimulitype.csv")
save_emm(val_emms$type$contrasts,
         "DataEMMs/Valence_pairwise_stimulitype.csv")
save_emm(val_emms$valence$emmeans,
         "DataEMMs/Valence_emmeans_stimulus_valence.csv")
save_emm(val_emms$valence$contrasts,
         "DataEMMs/Valence_negative_vs_neutral.csv")
save_emm(val_emms$within_pairs,
         "DataEMMs/Valence_pairwise_within_valence.csv")
save_emm(Valence_cell_pairs,
         "DataEMMs/Valence_pairwise_valence_by_behaviour_category.csv")

# Behaviour model
save_emm(beh_emms$cells,
         "DataEMMs/behaviour_emmeans_observed_valence_by_behaviour_category.csv")
save_emm(beh_emms$group$emmeans,
         "DataEMMs/behaviour_emmeans_participant_group.csv")
save_emm(beh_emms$group$contrasts,
         "DataEMMs/behaviour_pairwise_participant_group.csv")
save_emm(beh_emms$type$emmeans,
         "DataEMMs/behaviour_emmeans_stimulitype.csv")
save_emm(beh_emms$type$contrasts,
         "DataEMMs/behaviour_pairwise_stimulitype.csv")
save_emm(beh_emms$valence$emmeans,
         "DataEMMs/behaviour_emmeans_stimulus_valence.csv")
save_emm(beh_emms$valence$contrasts,
         "DataEMMs/behaviour_negative_vs_neutral.csv")
save_emm(beh_emms$within_pairs,
         "DataEMMs/behaviour_pairwise_within_valence.csv")
save_emm(behaviour_cell_pairs,
         "DataEMMs/behaviour_pairwise_valence_by_behaviour_category.csv")


# Cue use ####
# Settings ####


cue_vars <- c(
  "General_Posture",
  "Direction_Moving",
  "Speed_Moving",
  "Head",
  "Tail",
  "Ears",
  "Trunk"
)

# Group names (in plotting/reference order) and colours
group_colours <- c(
  "Novice"                = "#ADD8E6",
  "Live/work alongside"   = "#4DAF4A",
  "Vocational experience" = "#F781BF"
)

# Axis labels: readable names, with two-word cues split over two lines
cue_axis_labels <- c(
  "General_Posture"  = "General\nposture",
  "Direction_Moving" = "Direction\nmoving",
  "Speed_Moving"     = "Speed\nmoving",
  "Head"             = "Head",
  "Tail"             = "Tail",
  "Ears"             = "Ears",
  "Trunk"            = "Trunk"
)

cue_p_adjust <- "holm"   
cue_run_loo  <- TRUE    # leave-one-participant-out check (slow with many participants)


# Read in cue data ####


cuedata <- read.csv(
  "Data/HU_PostTrials.csv",
  header = TRUE,
  stringsAsFactors = FALSE,
  na.strings = c("", "NA"),
  check.names = FALSE
)

# Check required variables
cue_required_vars <- c("Group", cue_vars)
cue_missing_vars <- setdiff(cue_required_vars, names(cuedata))

if (length(cue_missing_vars) > 0) {
  stop("Missing cue variables: ", paste(cue_missing_vars, collapse = ", "))
}



# Prepare variables ####


cue_wide <- cuedata %>%
  mutate(
    Participant_ID = factor(Participant_ID),
    # Old label "Work directly with" is renamed "Vocational experience";
    # data already using the new label are left as they are
    ParticipantGroup = factor(
      recode(trimws(Group), "Work directly with" = "Vocational experience"),
      levels = names(group_colours)
    ),
    across(all_of(cue_vars), as.numeric)
  )

# Group labels that don't match the levels above become NA - stop if so
if (any(is.na(cue_wide$ParticipantGroup))) {
  stop("Some Group values didn't match the expected levels: ",
       paste(unique(cue_wide$Group[is.na(cue_wide$ParticipantGroup)]),
             collapse = ", "))
}

cue_wide <- cue_wide %>%
  filter(if_all(all_of(cue_vars), ~ !is.na(.x)))

# Novice as reference. Named columns (rather than 2, 3) keep the
# Cue:ParticipantGroup coefficient names readable.
cue_wide$ParticipantGroup <- relevel(cue_wide$ParticipantGroup, ref = "Novice")
contrasts(cue_wide$ParticipantGroup) <- contr.treatment(
  levels(cue_wide$ParticipantGroup),
  base = which(levels(cue_wide$ParticipantGroup) == "Novice")
)


# Basic checks ####


table(cue_wide$ParticipantGroup)
colSums(is.na(cuedata[, c("Group", cue_vars)]))
sapply(cue_wide[, cue_vars], function(x) sort(unique(x)))   # should be 0 and 1 only

if (!all(unlist(cue_wide[, cue_vars]) %in% c(0, 1))) {
  stop("Cue columns must contain only 0 and 1")
}



# Binomial models (one per cue) ####
#   - Intercept           = Novice log-odds of selecting the cue
#   - ParticipantGroup... = log odds ratio, experienced group vs Novice

# Check 1: Sample size per cue ####

# Logistic regression needs enough "events" (selected) AND "non-events" (not selected). 
# >= 10 of the rarer outcome per estimated parameter (3 here: intercept + 2 group terms), i.e. >= ~30.
# Below that, estimates are imprecise and p-values less reliable

cue_bin_events <- cue_cells %>%
  group_by(Cue) %>%
  summarise(
    selected     = sum(n_used),
    not_selected = sum(n - n_used),
    rarer        = min(selected, not_selected),
    .groups = "drop"
  ) %>%
  mutate(low_events = rarer < 10 * 3)

cue_bin_events

if (any(cue_bin_events$low_events)) {
  message("Fewer than ~30 of the rarer outcome for: ",
          paste(cue_bin_events$Cue[cue_bin_events$low_events], collapse = ", "),
          ". Interpret these cues cautiously.")
}

# Counts for every cue x group: how many selected and did NOT select it.
# Small not-selected (or selected) counts in a group mean wide CIs for that group's comparisons.
cue_cells %>%
  mutate(n_not_used = n - n_used, prop = round(prop, 2)) %>%
  select(Cue, ParticipantGroup, n, n_used, n_not_used, prop) %>%
  print(n = Inf)

# General posture and ears flagged as cues where there were very few people who did not select these
cue_cells %>%
  filter(Cue %in% c("General_Posture", "Ears")) %>%
  mutate(n_not_used = n - n_used, prop = round(prop, 2)) %>%
  select(Cue, ParticipantGroup, n, n_used, n_not_used, prop)
# Almost all people select general posture across groups, almost all
# people select ears but moreso for experienced groups
# Treat with caution - CIs may be wide as a result - some where only a few did not select the cue
# A tibble: 6 × 6
#Cue             ParticipantGroup          n n_used n_not_used  prop
#<fct>           <fct>                 <int>  <dbl>      <dbl> <dbl>
#1 General_Posture Novice                   90     83          7  0.92
#2 General_Posture Live/work alongside      50     47          3  0.94
#3 General_Posture Vocational experience    90     88          2  0.98
#4 Ears            Novice                   90     73         17  0.81
#5 Ears            Live/work alongside      50     46          4  0.92
#6 Ears            Vocational experience    90     87          3  0.97


# Check separation per cue ####

cue_bin_separation <- cue_cells %>%
  group_by(Cue) %>%
  summarise(separation = any(prop %in% c(0, 1)), .groups = "drop")

cue_bin_separation

if (any(cue_bin_separation$separation)) {
  stop("Separation (a group at 0% or 100%) in: ",
       paste(cue_bin_separation$Cue[cue_bin_separation$separation], collapse = ", "),
       ". glm() results for these cues would be unreliable.")
} else {
  message("No separation.")
}


# Fit one model per cue ####

# For each cue: a full model (Group) and a null model (intercept only, i.e. all groups select the cue equally often). 
# The null model is needed for the per-cue overall test.

# ---------------------------------------------------------
# Helper functions ####
# ---------------------------------------------------------

fit_cue_bin <- function(cue) {
  d <- cue_wide %>%
    select(Participant_ID, ParticipantGroup, all_of(cue)) %>%
    rename(Used = all_of(cue))
  
  full <- glm(Used ~ ParticipantGroup, family = binomial, data = d)
  null <- glm(Used ~ 1, family = binomial, data = d)
  
  list(cue = cue, data = d, full = full, null = null)
}

cue_bin_models <- lapply(cue_vars, fit_cue_bin)
names(cue_bin_models) <- cue_vars

# Model summaries (one per cue)
lapply(cue_bin_models, function(m) summary(m$full))


# Check Convergence ####

cue_bin_convergence <- tibble(
  Cue = cue_vars,
  converged = sapply(cue_bin_models, function(m) m$full$converged)
)

cue_bin_convergence

if (!all(cue_bin_convergence$converged)) {
  warning("Some cue models did not converge: ",
          paste(cue_bin_convergence$Cue[!cue_bin_convergence$converged], collapse = ", "))
}


# Model fit ####
# fitted values reproduce the observed proportions.

cue_bin_fit_check <- bind_rows(lapply(cue_bin_models, function(m) {
  m$data %>%
    mutate(fitted = fitted(m$full)) %>%
    group_by(ParticipantGroup) %>%
    summarise(observed = mean(Used), fitted = mean(fitted), .groups = "drop") %>%
    mutate(Cue = m$cue)
})) %>%
  mutate(difference = round(observed - fitted, 4))

cue_bin_fit_check   # difference should be 0 for every row


# Per-cue overall tests: does group matter for each cue? ####

# Likelihood ratio test of full vs null model (df = 2) for each cue,
# Holm-corrected across the 7 cues.

cue_bin_lrt <- bind_rows(lapply(cue_bin_models, function(m) {
  a <- anova(m$null, m$full, test = "Chisq")
  tibble(
    Cue = m$cue,
    Chisq = a$Deviance[2],
    Df = a$Df[2],
    p_value = a$`Pr(>Chi)`[2]
  )
})) %>%
  mutate(
    Cue = factor(Cue, levels = cue_vars),
    p_adj = p.adjust(p_value, method = cue_p_adjust),
    overall_sig = p_adj < 0.05
  )

cue_bin_lrt

write_csv(cue_bin_lrt, "Data/Cue_bin_per_cue_likelihood_ratio_tests.csv")


# Pairwise group comparisons within each cue ####

# emmeans gives each group's estimated proportion and the three pairwise odds ratios per cue. reverse = TRUE gives later / earlier group:
#   (Live/work alongside) / Novice
#   Vocational experience / Novice
#   Vocational experience / (Live/work alongside)
# Odds ratio > 1 = the first-named group selected the cue more often.

cue_group_levels <- levels(cue_wide$ParticipantGroup)
cue_pair_index <- combn(cue_group_levels, 2)   # same order as pairs(reverse = TRUE)

cue_bin_emm_one <- function(m) {
  emm <- emmeans(m$full, ~ ParticipantGroup, type = "response")
  prs <- pairs(emm, reverse = TRUE, adjust = "none")
  #reverse = TRUE sets the direction to later group ÷ earlier group
  # so the comparisons read "(Live/work alongside) / Novice", "Vocational experience / Novice" and "Vocational experience / (Live/work alongside)". 
  # An odds ratio above 1 means the first-named group selected the cue more often.  
  
  #output into table format:  
  list(
    emmeans = as.data.frame(emm) %>% mutate(Cue = m$cue),
    pairs = as.data.frame(prs) %>%
      left_join(as.data.frame(confint(prs)) %>%
                  select(contrast, asymp.LCL, asymp.UCL),
                by = "contrast") %>%
      mutate(
        Cue = m$cue,
        reference  = cue_pair_index[1, ],
        comparison = cue_pair_index[2, ]
      )
  )
}

cue_bin_emm_list <- lapply(cue_bin_models, cue_bin_emm_one)

# Estimated proportion of each group selecting each cue
cue_bin_emmeans <- bind_rows(lapply(cue_bin_emm_list, `[[`, "emmeans")) %>%
  mutate(Cue = factor(Cue, levels = cue_vars))

cue_bin_emmeans

# All 21 pairwise comparisons, Holm-corrected together
cue_bin_pairs <- bind_rows(lapply(cue_bin_emm_list, `[[`, "pairs")) %>%
  mutate(
    Cue = factor(Cue, levels = cue_vars),
    p_adj = p.adjust(p.value, method = cue_p_adjust)   # across all 21
  ) %>%
  left_join(cue_bin_lrt %>% select(Cue, overall_sig), by = "Cue") %>%
  mutate(
    # one star = significant pairwise difference AND significant per-cue
    # overall test (pairwise results for non-significant cues aren't
    # interpreted)
    stars = ifelse(p_adj < 0.05 & overall_sig, "*", "")
  )

# Check the group labels line up with the emmeans contrast labels
stopifnot(all(mapply(
  function(con, a, b) grepl(a, con, fixed = TRUE) & grepl(b, con, fixed = TRUE),
  cue_bin_pairs$contrast, cue_bin_pairs$reference, cue_bin_pairs$comparison
)))

cue_bin_pairs

# Subsets for reporting
cue_bin_vs_novice <- cue_bin_pairs %>% filter(reference == "Novice")
cue_bin_between_experienced <- cue_bin_pairs %>% filter(reference != "Novice")

cue_bin_vs_novice
cue_bin_between_experienced
cue_bin_pairs %>% filter(stars != "")   # significant differences only

save_emm(cue_bin_emmeans, "DataEMMs/Cue_bin_emmeans_group_by_cue.csv")
save_emm(cue_bin_pairs, "DataEMMs/Cue_bin_pairwise_all_groups_by_cue.csv")



# Save model objects ####

saveRDS(cue_bin_models, "Data/Model_outputs/Cue_bin_models.rds")
capture.output(lapply(cue_bin_models, function(m) summary(m$full)),
               file = "Data/Model_outputs/Cue_bin_models_summaries.txt")
