use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError, mpsc};
use std::time::{Duration, Instant};

use snake_domain::{Direction, Point};

use crate::{
    config::AiConfig,
    floodfill::flood_fill,
    grid::Grid,
    model::AgentState,
    search::{RootChildRecord, RootSearch, SearchContext, prefer_hopeful_move, reconstruct_pv, search_root},
    tt::TranspositionTable,
    zobrist::Zobrist,
};

#[derive(Debug, Clone)]
pub struct Decision {
    pub best_move: Direction,
    pub score: i32,
    pub log: String,
    pub root_children: Vec<RootChildRecord>,
    pub pv: Vec<Direction>,
    pub search_nodes: u64,
    /// Depth, in turns, the decision was searched to.
    pub depth: usize,
}

struct BrainMemory {
    zobrist: Option<Arc<Zobrist>>,
    max_grid: usize,
}

thread_local! {
    static BRAIN_MEM: RefCell<BrainMemory> = const { RefCell::new(BrainMemory { zobrist: None, max_grid: 0 }) };
}

/// Tables not in use. Each search takes one for itself, so searches running at the same time (a server playing several
/// games) never wait for each other; one search at a time always gets the same table back.
static SPARE_TTS: Mutex<Vec<Arc<TranspositionTable>>> = Mutex::new(Vec::new());
static WORKER_POOL: OnceLock<Mutex<WorkerPool>> = OnceLock::new();
static NEVER_STOPPED: AtomicBool = AtomicBool::new(false);

fn get_worker_pool() -> &'static Mutex<WorkerPool> {
    WORKER_POOL.get_or_init(|| Mutex::new(WorkerPool::new()))
}

fn depth_based_tt_entries(turns: usize) -> usize {
    match turns {
        0..=2 => 1 << 14,   // 16k entries (~1MB)
        3..=4 => 1 << 15,   // 32k entries (~2MB)
        5..=6 => 1 << 16,   // 64k entries (~4MB)
        7..=10 => 1 << 18,  // 256k entries (~16MB)
        _ => 1 << 22,       // 4M entries (~256MB)
    }
}

fn resolve_tt_entries(cfg: &AiConfig) -> usize {
    if cfg.runtime.hash_mb > 0 {
        let entries = TranspositionTable::entries_for_hash_mb(cfg.runtime.hash_mb);
        if entries > 0 {
            return entries;
        }
    }
    depth_based_tt_entries(cfg.max_depth)
}

fn resolve_thread_count(cfg: &AiConfig) -> usize {
    if cfg.runtime.threads > 0 {
        return cfg.runtime.threads;
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

#[inline]
fn format_duration_ns(duration_ns: u128) -> String {
    let whole_ms = duration_ns / 1_000_000;
    let fractional_ns = duration_ns % 1_000_000;
    format!("{whole_ms}.{fractional_ns:06}ms")
}

#[inline]
fn get_or_init_zobrist(cols: i32, rows: i32) -> Option<Arc<Zobrist>> {
    if cols <= 0 || rows <= 0 {
        return None;
    }

    BRAIN_MEM.with(|mem_cell| {
        let mut mem_ref = mem_cell.borrow_mut();
        let size = (cols * rows) as usize;
        if size > mem_ref.max_grid || mem_ref.zobrist.as_ref().is_none_or(|z| z.width != cols || z.height != rows) {
            mem_ref.zobrist = Some(Arc::new(Zobrist::new(cols, rows)));
            mem_ref.max_grid = size;
        }
        mem_ref.zobrist.clone()
    })
}

/// A table of this search's own, emptied (by generation) and sized for it.
fn take_tt(cfg: &AiConfig) -> Arc<TranspositionTable> {
    let mut tt = SPARE_TTS.lock().unwrap().pop().unwrap_or_else(|| Arc::new(TranspositionTable::new(1 << 22)));
    Arc::get_mut(&mut tt)
        .expect("a spare table has no other owner")
        .prepare_for_search(resolve_tt_entries(cfg));
    tt
}

fn return_tt(tt: Arc<TranspositionTable>) {
    SPARE_TTS.lock().unwrap().push(tt);
}

#[inline]
fn accumulate_perf_stats(total: &mut crate::PerfStats, stats: &crate::PerfStats) {
    total.nodes += stats.nodes;

    #[cfg(feature = "profiling")]
    {
        total.eval_calls += stats.eval_calls;
        total.eval_duration += stats.eval_duration;
        total.voronoi_calls += stats.voronoi_calls;
        total.voronoi_duration += stats.voronoi_duration;
        total.floodfill_calls += stats.floodfill_calls;
        total.floodfill_duration += stats.floodfill_duration;
        total.move_gen_calls += stats.move_gen_calls;
        total.move_gen_duration += stats.move_gen_duration;
    }
}

#[derive(Clone)]
struct SearchTask<const W: usize, const N: usize> {
    build_debug: bool,
    grid: Grid<W, N>,
    me: AgentState,
    enemy: AgentState,
    cfg: Arc<AiConfig>,
    zobrist: Arc<Zobrist>,
    initial_hash: u64,
    grid_size: usize,
    max_depth: usize,
    tt: Arc<TranspositionTable>,
    /// Raised by the main thread when it is done, to end the helpers.
    stop: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

struct WorkerResult {
    thread_id: usize,
    root: RootSearch,
    stats: crate::PerfStats,
}

#[allow(clippy::large_enum_variant)]
enum WorkerCommand {
    Search {
        task: WorkerTask,
        result_tx: mpsc::Sender<WorkerResult>,
    },
    Shutdown,
}

struct WorkerHandle {
    tx: mpsc::Sender<WorkerCommand>,
    join: Option<std::thread::JoinHandle<()>>,
}

struct WorkerPool {
    workers: Vec<WorkerHandle>,
}

impl WorkerPool {
    fn new() -> Self {
        Self { workers: Vec::new() }
    }

    fn ensure_workers(&mut self, num_threads: usize) {
        while self.workers.len() < num_threads {
            let thread_id = self.workers.len();
            let (tx, rx) = mpsc::channel();
            let join = std::thread::Builder::new()
                .name(format!("snake-search-{thread_id}"))
                .spawn(move || worker_loop(thread_id, rx))
                .expect("search worker spawn");
            self.workers.push(WorkerHandle { tx, join: Some(join) });
        }
    }

    fn run(&mut self, num_threads: usize, task: &WorkerTask) -> (RootSearch, crate::PerfStats) {
        self.ensure_workers(num_threads);

        let (result_tx, result_rx) = mpsc::channel();
        for worker in self.workers.iter().take(num_threads) {
            let task_clone = task.clone();

            worker
                .tx
                .send(WorkerCommand::Search {
                    task: task_clone,
                    result_tx: result_tx.clone(),
                })
                .expect("search worker send");
        }
        drop(result_tx);

        let mut primary_res = None;
        let mut total_stats = crate::PerfStats::default();
        for _ in 0..num_threads {
            let worker_result = result_rx.recv().expect("search worker result");
            accumulate_perf_stats(&mut total_stats, &worker_result.stats);
            if worker_result.thread_id == 0 {
                primary_res = Some(worker_result.root);
            }
        }

        (primary_res.expect("missing primary search result"), total_stats)
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        for worker in &self.workers {
            let _ = worker.tx.send(WorkerCommand::Shutdown);
        }
        for worker in &mut self.workers {
            if let Some(join) = worker.join.take() {
                let _ = join.join();
            }
        }
    }
}

fn reset_worker_state(history: &mut [Vec<i32>; 2], grid_size: usize) {
    let used_history = grid_size * 4;
    for side_history in history {
        if side_history.len() != used_history {
            *side_history = vec![0; used_history];
        } else {
            side_history.fill(0);
        }
    }
}

fn execute_search_task<const W: usize, const N: usize>(
    thread_id: usize,
    mut task: SearchTask<W, N>,
    history: &mut [Vec<i32>; 2],
) -> WorkerResult {
    crate::PERF_STATS.with(|s| *s.borrow_mut() = crate::PerfStats::default());

    reset_worker_state(history, task.grid_size);

    let mut search_ctx = SearchContext {
        root_depth: 0,
        collect_root_children: task.build_debug && thread_id == 0,
        history_table: history,
        cfg: &task.cfg,
        tt: &task.tt,
        zobrist: task.zobrist.as_ref(),
        thread_id,
        nodes_searched: 0,
        stop: &task.stop,
        deadline: task.deadline,
        aborted: false,
        root_first: None,
    };

    // Helpers only feed the shared table: they keep deepening until the main thread is done.
    let max_depth = if thread_id == 0 { task.max_depth } else { task.max_depth.saturating_add(8) };

    let mut root = search_root(
        &mut task.grid,
        &mut task.me,
        &mut task.enemy,
        task.initial_hash,
        max_depth,
        &mut search_ctx,
    );
    if thread_id == 0 {
        task.stop.store(true, Ordering::Relaxed);
        // The flag is for the helpers. The hopeful-move step below searches too, and must not be cut off by it.
        search_ctx.stop = &NEVER_STOPPED;
        search_ctx.aborted = false;
    }

    if thread_id == 0
        && let Some(mv) = prefer_hopeful_move(
            &mut task.grid,
            &mut task.me,
            &mut task.enemy,
            task.initial_hash,
            &root.result,
            &mut search_ctx,
        )
    {
        root.result.mv = Some(mv);
    }

    crate::PERF_STATS.with(|s| s.borrow_mut().nodes += search_ctx.nodes_searched);
    let stats = crate::PERF_STATS.with(|s| s.take());
    WorkerResult { thread_id, root, stats }
}

fn worker_loop(thread_id: usize, rx: mpsc::Receiver<WorkerCommand>) {
    let mut history = [Vec::new(), Vec::new()];

    while let Ok(command) = rx.recv() {
        match command {
            WorkerCommand::Search { task, result_tx } => {
                let result = match task {
                    // WorkerTask::Task64(t) => execute_search_task(thread_id, t, &mut history),
                    WorkerTask::Task128(t) => execute_search_task(thread_id, t, &mut history),
                    WorkerTask::Task192(t) => execute_search_task(thread_id, t, &mut history),
                    // WorkerTask::Task256(t) => execute_search_task(thread_id, t, &mut history),
                    // WorkerTask::Task320(t) => execute_search_task(thread_id, t, &mut history),
                    // WorkerTask::Task384(t) => execute_search_task(thread_id, t, &mut history),
                    WorkerTask::Task448(t) => execute_search_task(thread_id, t, &mut history),
                };
                let _ = result_tx.send(result);
            }
            WorkerCommand::Shutdown => break,
        }
    }
}

fn fallback_move<const W: usize, const N: usize>(grid: &Grid<W, N>, me: &AgentState) -> Direction {
    if me.body.is_empty() {
        return Direction::Up;
    }
    let head = me.body.head();
    let neighbors = [
        (head.x, head.y + 1, Direction::Up),
        (head.x, head.y - 1, Direction::Down),
        (head.x - 1, head.y, Direction::Left),
        (head.x + 1, head.y, Direction::Right),
    ];

    let mut candidates = Vec::new();
    for (x, y, dir) in neighbors {
        if grid.is_safe(x, y) {
            let ff = flood_fill(grid, x, y, 100, Some(&me.body), None);
            candidates.push((ff.count, dir));
        }
    }
    candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.0));
    candidates.first().map(|c| c.1).unwrap_or(Direction::Up)
}

pub fn warm_up_runtime(cols: i32, rows: i32, cfg: &AiConfig) {
    let _ = get_or_init_zobrist(cols, rows);
    return_tt(take_tt(cfg));
}

trait IntoWorkerTask {
    fn into_worker_task(self) -> WorkerTask;
}

macro_rules! build_worker_tasks {
    ($( $name:ident => ($w:literal, $n:literal) ),* $(,)?) => {
        enum WorkerTask {
            $( $name(SearchTask<$w, $n>), )*
        }

        impl Clone for WorkerTask {
            fn clone(&self) -> Self {
                match self {
                    $( Self::$name(t) => Self::$name(t.clone()), )*
                }
            }
        }

        $(
            impl IntoWorkerTask for SearchTask<$w, $n> {
                fn into_worker_task(self) -> WorkerTask {
                    WorkerTask::$name(self)
                }
            }
        )*
    };
}

build_worker_tasks! {
    // Task64 => (1, 64),
    Task128 => (2, 128),
    Task192 => (3, 192),
    // Task256 => (4, 256),
    // Task320 => (5, 320),
    // Task384 => (6, 384),
    Task448 => (7, 448),
}

pub fn decide_move(me: AgentState, enemy: AgentState, foods: &[Point], cols: i32, rows: i32, cfg: &AiConfig) -> Decision {
    decide_move_with_options(me, enemy, foods, cols, rows, cfg, false)
}

pub fn decide_move_debug(me: AgentState, enemy: AgentState, foods: &[Point], cols: i32, rows: i32, cfg: &AiConfig) -> Decision {
    decide_move_with_options(me, enemy, foods, cols, rows, cfg, true)
}

fn decide_move_with_options(
    me: AgentState,
    enemy: AgentState,
    foods: &[Point],
    cols: i32,
    rows: i32,
    cfg: &AiConfig,
    build_debug: bool,
) -> Decision {
    let area = (cols * rows) as usize;
    let required_words = area.div_ceil(64);

    match required_words {
        0..=2 => decide_move_inner::<2, 128>(me, enemy, foods, cols, rows, cfg, build_debug),
        3 => decide_move_inner::<3, 192>(me, enemy, foods, cols, rows, cfg, build_debug),
        _ => decide_move_inner::<7, 448>(me, enemy, foods, cols, rows, cfg, build_debug),
    }
}

fn decide_move_inner<const W: usize, const N: usize>(
    me: AgentState,
    enemy: AgentState,
    foods: &[Point],
    cols: i32,
    rows: i32,
    cfg: &AiConfig,
    build_debug: bool,
) -> Decision
where
    SearchTask<W, N>: IntoWorkerTask,
{
    crate::PERF_STATS.with(|s| *s.borrow_mut() = crate::PerfStats::default());

    let started = Instant::now();
    let grid = Grid::<W, N>::from_state(cols, rows, foods, &me.body, &enemy.body);

    let pre_worker_stats = crate::PERF_STATS.with(|s| *s.borrow());

    let grid_size = (cols * rows) as usize;

    let zobrist = get_or_init_zobrist(cols, rows).unwrap();
    let initial_hash = zobrist.compute_hash(&grid, &me, &enemy);

    let deadline = (cfg.runtime.move_time_ms > 0).then(|| started + Duration::from_millis(cfg.runtime.move_time_ms));
    let tt = take_tt(cfg);
    let num_threads = resolve_thread_count(cfg);
    let base_task = SearchTask {
        build_debug,
        grid: grid.clone(),
        me: me.clone(),
        enemy: enemy.clone(),
        cfg: Arc::new(cfg.clone()),
        zobrist: zobrist.clone(),
        initial_hash,
        grid_size,
        max_depth: cfg.max_depth,
        tt: tt.clone(),
        stop: Arc::new(AtomicBool::new(false)),
        deadline,
    };

    // The pool belongs to one search at a time; another one running at the same moment searches on its own thread instead of
    // waiting for it.
    let pool = if num_threads > 1 {
        match get_worker_pool().try_lock() {
            Ok(pool) => Some(pool),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    } else {
        None
    };
    let (primary_root, mut aggregated_stats) = if let Some(mut pool) = pool {
        let worker_task = base_task.into_worker_task();
        pool.run(num_threads, &worker_task)
    } else {
        let mut history = [Vec::new(), Vec::new()];
        let worker_result = execute_search_task(0, base_task, &mut history);
        (worker_result.root, worker_result.stats)
    };

    accumulate_perf_stats(&mut aggregated_stats, &pre_worker_stats);
    crate::PERF_STATS.with(|s| *s.borrow_mut() = aggregated_stats);

    let RootSearch { result, depth } = primary_root;
    let selected = result.mv.map(|m| m.dir).unwrap_or_else(|| fallback_move(&grid, &me));
    let score = result.score;
    let root_children = result.children;
    let pv = if build_debug {
        result.mv.map_or_else(Vec::new, |root_move| {
            reconstruct_pv(
                grid.clone(),
                me.clone(),
                enemy.clone(),
                initial_hash,
                root_move,
                depth,
                &tt,
                zobrist.as_ref(),
            )
        })
    } else {
        Vec::new()
    };
    return_tt(tt);

    let mut log = format!("Score: {}", score);
    if build_debug && root_children.is_empty() {
        log.push_str(" | FAILSAFE");
    }
    let elapsed = started.elapsed();
    log.push_str(" | ");
    log.push_str(&format_duration_ns(elapsed.as_nanos()));

    if cfg.debug_logging {
        let secs = elapsed.as_secs_f64();
        let nps = if secs > 0.0 {
            (aggregated_stats.nodes as f64 / secs) as u64
        } else {
            0
        };

        crate::PERF_STATS.with(|s| {
            let st = s.borrow();
            println!("PROFILING:");
            println!("Total time: {}", format_duration_ns(elapsed.as_nanos()));
            println!("Nodes ({} Threads): {} ({} NPS)", num_threads, st.nodes, nps);

            #[cfg(feature = "profiling")]
            {
                println!("Eval: {:>8} calls, {:?}", st.eval_calls, st.eval_duration);
                println!("Voronoi: {:>8} calls, {:?}", st.voronoi_calls, st.voronoi_duration);
                println!("Floodfill: {:>8} calls, {:?}", st.floodfill_calls, st.floodfill_duration);
                println!("MoveGen: {:>8} calls, {:?}", st.move_gen_calls, st.move_gen_duration);
            }
            println!("======\n");
        });
    }

    Decision {
        best_move: selected,
        score,
        log,
        root_children,
        pv,
        search_nodes: aggregated_stats.nodes,
        depth,
    }
}
