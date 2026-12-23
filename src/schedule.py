"""Step 4: weekly jobs, the fixed schedule and the cost-minimising MILP.

A planning week has 168 hourly slots (slot 0 = Monday 00:00 local time).
A schedule is a list with the start slot of every job (same order as the job list).
"""
import numpy as np
import pulp

from src.config import HOURS_PER_WEEK, JOBS, SEED


def make_jobs(week_number, window_scale=1.0):
    """Create all jobs of one week.

    The random durations (compressed-air refill) depend only on the week number and the
    seed, so every strategy and every window scale sees exactly the same jobs.
    """
    rng = np.random.default_rng(SEED + week_number)
    jobs = []
    for job_type in JOBS:
        for day in job_type["days"]:
            duration = job_type["duration"]
            if isinstance(duration, tuple):
                duration = int(rng.integers(duration[0], duration[1] + 1))
            release = day * 24 + job_type["release_hour"]
            window = max(duration, round(job_type["window_hours"] * window_scale))
            deadline = min(release + window, HOURS_PER_WEEK)   # cut at the end of the week
            jobs.append({"name": f"{job_type['name']}_{day}", "machine": job_type["machine"],
                         "duration": duration, "power_kw": job_type["power_kw"],
                         "release": release, "deadline": deadline,
                         "fixed_hour": job_type["fixed_hour"]})
    return jobs


def possible_starts(job):
    """All start slots that keep the job inside its window [release, deadline)."""
    return range(job["release"], job["deadline"] - job["duration"] + 1)


def energy_weighted_sum(job, start, hourly_values):
    """power (MW) x sum of hourly values over the job's run time.

    With prices (EUR/MWh) this is the cost in EUR,
    with CO2 intensity (g/kWh = kg/MWh) it is the emission in kg.
    """
    return job["power_kw"] / 1000 * float(np.sum(hourly_values[start:start + job["duration"]]))


def fixed_schedule(jobs):
    """Each job starts at the first fixed hour (08:00, forklift 22:00) after its release.

    If that would end after the deadline (e.g. Sunday forklift at the end of the week),
    the job starts as late as the window allows.
    """
    starts = []
    for job in jobs:
        start = job["release"] + (job["fixed_hour"] - job["release"]) % 24
        starts.append(min(start, job["deadline"] - job["duration"]))
    return starts


def milp_schedule(jobs, prices):
    """Cost-minimising schedule (PuLP + CBC).

    x[j, t] = 1 if job j starts in slot t.  Minimise total cost such that
    every job starts exactly once inside its window and every machine runs
    at most one job at a time.
    """
    problem = pulp.LpProblem("weekly_schedule", pulp.LpMinimize)
    x = {(j, t): problem.add_variable(f"x_{j}_{t}", cat="Binary")
         for j, job in enumerate(jobs) for t in possible_starts(job)}

    # Tiny tie-breaker (1e-6 EUR per slot): among equally cheap starts take the earliest,
    # so the result is the same in every run.
    problem += pulp.lpSum((energy_weighted_sum(jobs[j], t, prices) + 1e-6 * t) * var
                          for (j, t), var in x.items())

    for j, job in enumerate(jobs):
        problem += pulp.lpSum(x[j, t] for t in possible_starts(job)) == 1

    for machine in {job["machine"] for job in jobs}:
        on_machine = [j for j, job in enumerate(jobs) if job["machine"] == machine]
        for slot in range(HOURS_PER_WEEK):
            # job j is running in this slot if it started in one of the last `duration` slots
            running = [x[j, t] for j in on_machine
                       for t in range(slot - jobs[j]["duration"] + 1, slot + 1) if (j, t) in x]
            if len(running) > 1:
                problem += pulp.lpSum(running) <= 1

        if hasattr(pulp, "PULP_CBC_CMD"):
        # PuLP 3.x: bundled CBC solver, solve() returns an int status (1 = optimal)
            problem.solve(pulp.PULP_CBC_CMD(msg=False, gapRel=0))
            optimal = pulp.LpStatus[problem.status] == "Optimal"
            status = pulp.LpStatus[problem.status]
        else:
            # PuLP 4.x (needs Python 3.12+): solve() returns a result object
            result = problem.solve(pulp.COIN_CMD(msg=False, gapRel=0))
            # With gap 0, CBC's "optimal within gap tolerance" (GapLimit) means a gap of ~1e-12: optimal.
            optimal = result.status in (pulp.LpSolveStatus.Optimal, pulp.LpSolveStatus.GapLimit)
            status = result.status
        if not optimal:
            raise RuntimeError(f"MILP not optimal: {status}")
    return [next(t for t in possible_starts(job) if x[j, t].value() > 0.5)
            for j, job in enumerate(jobs)]


def schedule_total(jobs, starts, hourly_values):
    """Sum of energy_weighted_sum over all jobs (total cost in EUR or CO2 in kg)."""
    return sum(energy_weighted_sum(job, start, hourly_values) for job, start in zip(jobs, starts))


def make_schedules(jobs, actual_prices, forecast_prices):
    """The three strategies on the same jobs: fixed, forecast-based MILP, perfect-knowledge MILP."""
    return {"fixed": fixed_schedule(jobs),
            "forecast": milp_schedule(jobs, forecast_prices),
            "perfect": milp_schedule(jobs, actual_prices)}
