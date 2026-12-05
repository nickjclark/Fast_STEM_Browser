//! The FFT thread: jobs in, pictures out, the newest first.

use super::*;

impl FftWorker {
    pub fn new(threads: Option<usize>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let cores = threads.unwrap_or_else(crate::lanes::cores);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads((cores / 2).clamp(1, 8))
            .thread_name(|i| format!("fft{i}"))
            .start_handler(|_| crate::background_priority(1))
            .build()
            .expect("thread pool");
        let sh = Arc::new(WorkerShared { m: Mutex::new(WorkerState::default()), cv: Condvar::new(), pool, wake });
        let s2 = sh.clone();
        std::thread::Builder::new().name("fft".into()).spawn(move || worker(s2)).expect("fft thread");
        FftWorker { sh }
    }

    /// These jobs are what is wanted now, most important first. Anything else is dropped, and a
    /// job already running carries on if it is still in the list.
    pub fn want(&self, jobs: Vec<Job>) {
        self.ask(jobs, false);
    }

    /// As [`FftWorker::want`], but a job already running is allowed to finish even if it is no
    /// longer wanted. While something is being dragged, a new request every frame would otherwise
    /// cancel each FFT before it was done, and none would ever appear.
    pub fn want_live(&self, jobs: Vec<Job>) {
        self.ask(jobs, true);
    }

    pub(super) fn ask(&self, jobs: Vec<Job>, finish_running: bool) {
        let mut st = self.sh.m.lock().unwrap();
        if let Some((k, stop)) = &st.running {
            if !finish_running && !jobs.iter().any(|j| j.key == *k) {
                stop.store(true, Ordering::Relaxed);
            }
        }
        // A job told to stop will throw its result away, so asking for it again has to queue it.
        let running = st.running.as_ref().filter(|r| !r.1.load(Ordering::Relaxed)).map(|r| r.0);
        st.queue = jobs.into_iter().filter(|j| Some(j.key) != running && !st.crashed.contains(&j.key)).collect();
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Look for the spot nearest a click. The answer comes from [`FftWorker::take_spots`].
    pub fn find_spot(&self, id: u64, image: Arc<FftImage>, click: [f64; 2], reach: f64) {
        self.sh.m.lock().unwrap().spot_jobs.push(SpotJob { id, image, click, reach });
        self.sh.cv.notify_all();
    }

    /// These FFTs are wanted in log-polar form. Any others still waiting are dropped.
    pub fn want_polar(&self, images: Vec<Arc<FftImage>>) {
        let mut st = self.sh.m.lock().unwrap();
        st.polar_jobs = images.into_iter().filter(|m| m.polar.get().is_none()).collect();
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Answers to clicks since the last call.
    pub fn take_spots(&self) -> Vec<(u64, Option<[f64; 2]>)> {
        std::mem::take(&mut self.sh.m.lock().unwrap().spots)
    }

    /// Finished FFTs since the last call.
    pub fn take(&self) -> Vec<(u64, Arc<FftImage>)> {
        std::mem::take(&mut self.sh.m.lock().unwrap().done)
    }

    /// Something is queued or running.
    pub fn busy(&self) -> bool {
        let st = self.sh.m.lock().unwrap();
        st.running.is_some() || !st.queue.is_empty() || !st.done.is_empty() || !st.spot_jobs.is_empty() || !st.spots.is_empty() || !st.polar_jobs.is_empty() || st.polar_busy
    }
}

impl Drop for FftWorker {
    fn drop(&mut self) {
        let mut st = self.sh.m.lock().unwrap();
        st.quit = true;
        if let Some((_, stop)) = &st.running {
            stop.store(true, Ordering::Relaxed);
        }
        drop(st);
        self.sh.cv.notify_all();
    }
}

pub(super) fn worker(sh: Arc<WorkerShared>) {
    crate::background_priority(1);
    loop {
        let (job, stop) = {
            let mut st = sh.m.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if !st.spot_jobs.is_empty() {
                    let j = st.spot_jobs.remove(0);
                    drop(st);
                    let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sh.pool.install(|| find_spot(&j.image, j.click, j.reach)))).unwrap_or(None);
                    sh.m.lock().unwrap().spots.push((j.id, found));
                    (sh.wake)();
                    st = sh.m.lock().unwrap();
                    continue;
                }
                if !st.polar_jobs.is_empty() {
                    let image = st.polar_jobs.remove(0);
                    st.polar_busy = true;
                    drop(st);
                    sh.pool.install(|| {
                        image.polar.get_or_init(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make_polar(&image))).unwrap_or(None).map(Arc::new));
                    });
                    sh.m.lock().unwrap().polar_busy = false;
                    (sh.wake)();
                    st = sh.m.lock().unwrap();
                    continue;
                }
                if !st.queue.is_empty() {
                    let job = st.queue.remove(0);
                    let stop = Arc::new(AtomicBool::new(false));
                    st.running = Some((job.key, stop.clone()));
                    break (job, stop);
                }
                st = sh.cv.wait(st).unwrap();
            }
        };
        let flag = Stop::flag(stop);
        // This is a plain thread, so waiting here for the pool is safe.
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sh.pool.install(|| match &job.work {
                Work::Transform(r) => compute(r, &flag).ok(),
                Work::Difference(a, b) => difference(a, b),
                #[cfg(test)]
                Work::Held(r, b) => {
                    b.wait();
                    compute(r, &flag).ok()
                }
            })
        }));
        let mut st = sh.m.lock().unwrap();
        st.running = None;
        let made = made.unwrap_or_else(|_| {
            st.crashed.insert(job.key);
            None
        });
        if let Some(m) = made.filter(|_| !flag.stale()) {
            st.done.push((job.key, Arc::new(m)));
        }
        drop(st);
        (sh.wake)();
    }
}
