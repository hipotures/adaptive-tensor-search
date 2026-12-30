impl Run {
    // Immutable numbered batches form the checkpoint. Replay reconstructs the
    // exact key dictionary and skips completed solver calls, including models.
    fn batch(
        &mut self,
        phase: usize,
        items: &[(usize, TensorF2)],
        goal: usize,
        cache: &mut Cache,
        meta: Value,
    ) -> Vec<Row> {
        self.guard();
        let name = self.checkpoint();
        let mut keys = vec![];
        let mut jobs = vec![];
        let mut hash = Sha256::new();
        for (id, t) in items {
            let k = Key::new(t, goal, self.config.nodes);
            hash.update(id.to_le_bytes());
            for n in t.dims {
                hash.update(n.to_le_bytes())
            }
            for w in &t.bits {
                hash.update(w.to_le_bytes())
            }
            let owner = *cache.by_key.entry(k).or_insert_with(|| {
                jobs.push((*id, t));
                *id
            });
            keys.push((*id, owner))
        }
        let spec = json!({"phase":phase,"goal":goal,"limit":self.config.nodes,"meta":meta,"input":format!("{:x}",hash.finalize()),"keys":keys});
        let tree = ReductionTree {
            config: self.config,
        };
        let records: Vec<Row> = if Path::new(&name).exists() {
            let x = unseal(&name);
            assert_eq!(x["spec"], spec);
            serde_json::from_value(x["new"].clone()).unwrap()
        } else {
            let records: Vec<Row> = std::thread::scope(|scope| {
                let mut work = vec![];
                for chunk in jobs.chunks(jobs.len().div_ceil(12).max(1)) {
                    work.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&(id, t)| Row::evaluate(id, t, goal, tree))
                            .collect::<Vec<_>>()
                    }));
                }
                work.into_iter().flat_map(|x| x.join().unwrap()).collect()
            });
            let data: Vec<_> = records
                .iter()
                .zip(&jobs)
                .map(|(r, (_, t))| {
                    let mut x = serde_json::to_value(r).unwrap();
                    if r.model.is_some() || (goal == 17 && !r.cut()) {
                        x["tensor"] = json!({"dims":t.dims,"bits":t.bits})
                    }
                    x
                })
                .collect();
            sealed(&name, &json!({"spec":spec,"new":data}));
            records
        };
        assert_eq!(records.len(), jobs.len());
        for (row, (id, t)) in records.into_iter().zip(jobs) {
            assert_eq!((row.id, row.owner), (id, id));
            if let Some(w) = &row.model {
                assert!(w.len() <= goal && t.verified(w))
            }
            assert!(cache.values.insert(id, row).is_none());
        }
        self.seq += 1;
        keys.into_iter()
            .map(|(id, owner)| {
                let mut r = cache.values[&owner].clone();
                r.id = id;
                self.stats[phase].add(&r);
                r
            })
            .collect()
    }
}
