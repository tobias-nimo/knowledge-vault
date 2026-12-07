# The Baseball Encyclopedia
Baseball has a major influence on data science thanks to its **extensive statistical history spanning over a century**. Its discrete events make it ideal for quantitative analysis. Fans develop an early intuition for statistics, and some even become data scientists. The film _Moneyball_ remains one of the public's most recognizable examples of data science.

The full historical record is at [baseball-reference.com](http://www.baseball-reference.com).

![[1-1.png]]
> Statistical information on Babe Ruth's performance: season-by-season batting, pitching, and fielding records, plus team and award information.

## What the data contains
- **Performance statistics** for every player who ever stepped on the field: season summaries of batting, pitching, and fielding, plus teams and awards.
- **Metadata** on each player's life and career: vital statistics (height, weight, handedness), lifespan (when/where born and died), salary for every season, and transaction data (how they came to be the property of each team).

![[1-2.png]]
> Personal information on every major league player.

## Questions you could ask
**Baseball questions:**
- How can we best measure a player's skill or value?
- How fairly do trades between teams work out?
- What is the trajectory of performance as players mature and age?
- Does batting performance correlate with position played (are outfielders better hitters than infielders)?

The cohort of almost 20,000 players over 150 years is large and well-documented, so it can be used as a **proxy for larger, less-documented populations**.

**Demographic and social questions:**
- Do left-handed people have shorter lifespans than right-handers? Handedness is missing from most demographic data sets, and analysis of this one has been used to show that righties live longer.
- How often do people return to live where they were born?
- Do salaries reflect past, present, or future performance?
- How have heights and weights in the population changed over time?

> [!tip] Takeaways
> - **Metadata** often proves more interesting than the data we are supposed to care about (here, the statistical record of play).
> - A **statistical-proxy** means using the data set you have to substitute for the one you really want. The data set of your dreams probably doesn't exist or is locked behind a corporate wall, so a good data scientist is a pragmatist who sees what can be done with what they have.
