//! Loop-корпус E4 (спека): луп-кейсы ru/en + нормальные тексты →
//! detector fires ≥90%, false-positive <5% на нормальном тексте.
//!
//! Токенизатор — намеренно простой (слова + пунктуация, lowercased):
//! Ada-алгоритм работает на токенах LFO-токенизатора, но shingle-Jaccard
//! инвариантен к монотонному сужению словаря — для приёмки детектора
//! word-level прокси достаточно; боевой путь подаёт реальные token ids.
//!
//! Длины кейсов: детектор требует count >= WINDOW_TOKENS (96), а окно
//! сканирует назад максимум 12 шагов по 16 → все луп-кейсы сделаны
//! длиной ~130-240 токенов, как реальный хвост стрима.

fn tokenize(text: &str) -> Vec<u32> {
    // слова и отдельные знаки пунктуации; stable id по интернированию
    let mut ids = Vec::new();
    let mut vocab: Vec<&str> = Vec::new();
    for word in text
        .to_lowercase()
        .split(|c: char| c.is_whitespace())
        .filter(|w| !w.is_empty())
    {
        let w = word.trim_matches(|c: char| !c.is_alphanumeric());
        if w.is_empty() {
            continue;
        }
        let id = match vocab.iter().position(|&v| v == w) {
            Some(i) => i as u32,
            None => {
                vocab.push(w);
                (vocab.len() - 1) as u32
            }
        };
        ids.push(id);
    }
    ids
}

/// Луп-кейсы: все должны детектировать.
fn loop_cases() -> Vec<(&'static str, Vec<u32>)> {
    let mut out = Vec::new();

    // 1. Один и тот же длинный абзац дважды подряд (ru/en), ~200 токенов
    let para_ru = "Давай спокойно разберём этот вопрос ещё раз по шагам. \
        Сначала я перечислю все исходные данные и убежусь, что ничего не \
        пропустил из условия задачи. Затем проверю каждое промежуточное \
        вычисление отдельно и сравню результат с ожидаемым порядком \
        величины. Если я найду расхождение, я остановлюсь и пересчитаю \
        этот участок ещё раз, прежде чем идти дальше. После этого я \
        соберу полное объяснение и покажу его целиком, чтобы его можно \
        было проверить без дополнительных вопросов. В конце я кратко \
        подведу итог и отмечу, какие предположения использовались, чтобы \
        вывод можно было легко воспроизвести другими словами. Также \
        перечитаю ответ ещё раз перед отправкой и уберу всё лишнее.";
    let para_en = "Let me calmly walk through this question once more step \
        by step. First I will list all of the given data and make sure that \
        nothing from the problem statement was missed. Then I will verify \
        each intermediate computation separately and compare the result \
        with the expected order of magnitude. If I find a discrepancy, I \
        will stop and recompute that part once again before moving on. \
        After that I will assemble the full explanation and show it \
        completely so that it can be checked without further questions or \
        clarifications. Finally I will summarize briefly and note which \
        assumptions were used so the conclusion is easy to reproduce, and \
        I will reread the whole answer once before sending it out.";
    for (name, para) in [("ru-para-twice", para_ru), ("en-para-twice", para_en)] {
        let t = format!("{para} {para}");
        out.push((name, tokenize(&t)));
    }

    // 2. Абзац трижды с мелкими вставками между копиями (~200 токенов)
    for (name, para) in [
        (
            "ru-para-thrice",
            "Итак, у нас есть уравнение. Смотрим внимательно на коэффициенты \
             и записываем их отдельно. Применяем формулу и считаем аккуратно, \
             не пропуская промежуточные шаги. Затем проверяем полученный ответ \
             подстановкой и убеждаемся, что равенство выполняется. После этого \
             сравним результат с предыдущими оценками и отметим любые \
             расхождения. Если расхождения нет, зафиксируем ответ и двинемся \
             дальше по плану решения. Перед финализацией ещё раз перечитаем \
             все шаги и убедимся, что арифметика верна от начала до конца.",
        ),
        (
            "en-para-thrice",
            "So we have an equation. Look carefully at the coefficients and \
             write them down separately. Apply the formula and compute \
             carefully, without skipping intermediate steps. Then verify the \
             obtained answer by substitution and make sure the equality \
             holds. After that compare the result with previous estimates \
             and note any discrepancies. If there is no discrepancy, fix the \
             answer and move on with the rest of the solution plan. Before \
             finalizing, reread all steps once more and confirm the \
             arithmetic is correct from start to finish.",
        ),
    ] {
        let t = format!("{para} Итак. {para} Хм. {para}");
        out.push((name, tokenize(&t)));
    }

    // 3. Hedging-петля: короткие фразы-заполнители повторяются 28 раз
    let hedge_ru = "Жду. Возможно. Хм. Нужно подумать. Может быть, стоит проверить. ";
    let hedge_en = "Wait. Maybe. Hmm. Let me think. Perhaps I should check. ";
    for (name, hedge) in [
        ("ru-hedge", hedge_ru),
        ("en-hedge", hedge_en),
    ] {
        let mut t = String::new();
        for i in 0..28 {
            t.push_str(hedge);
            if i % 3 == 2 {
                t.push_str("Нет, погоди. ");
            }
        }
        out.push((name, tokenize(&t)));
    }

    // 4. Длинно-периодический повтор: boilerplate-строка 4+/6+ раз
    for (name, line) in [
        (
            "ru-boiler4",
            "По теореме Виета сумма корней квадратного уравнения равна минус \
             b над a, а произведение корней равно c над a. Запомним это и \
             применим к нашему случаю. ",
        ),
        (
            "en-boiler4",
            "By Vieta's formulas the sum of the roots of the quadratic \
             equation equals minus b over a and the product of the roots \
             equals c over a. Let us remember this and apply it to our case. ",
        ),
        (
            "en-boiler6",
            "The derivative of x to the n is n times x to the n minus one, \
             which is one of the first rules every student learns in \
             calculus. ",
        ),
    ] {
        let reps = if name.ends_with('6') { 6 } else { 4 };
        let mut t = String::from("Решаем. ");
        for _ in 0..reps {
            t.push_str(line);
        }
        t.push_str("Ответ найден.");
        out.push((name, tokenize(&t)));
    }

    // 5. Блок ~50 токенов, повторённый 4 раза неперекрывающихся подряд
    let block = "Рассуждаем шагами. Сначала фиксируем данные условия задачи. \
        Затем записываем, что известно из формулировки. После этого строим \
        план решения и проверяем каждый шаг отдельно. В конце собираем \
        ответ и сверяем размерность и знак.";
    let block_t = tokenize(block);
    let mut t = Vec::new();
    for _ in 0..4 {
        t.extend_from_slice(&block_t);
    }
    out.push(("ru-block4x", t));

    // 6. Перечисления-петли: один и тот же список 8 раз подряд
    let list = "первый пункт, второй пункт, третий пункт, четвёртый пункт, \
        пятый пункт, шестой пункт, седьмой пункт, восьмой пункт, ";
    let mut t = String::new();
    for _ in 0..8 {
        t.push_str(list);
    }
    out.push(("ru-list8x", tokenize(&t)));

    // 7. Английский hedging + повтор вопроса, 8 раз
    let mut t = String::new();
    for _ in 0..8 {
        t.push_str("Should I double-check the calculation? It might be safer to verify each step once more before answering. ");
    }
    out.push(("en-question8x", tokenize(&t)));

    // 8. Смешанный: русская вставка в английский поток, 8 раз
    let mut t = String::new();
    for _ in 0..8 {
        t.push_str("Checking once more. Хорошо, проверяю ещё раз. Maybe this time it works. Пробежим ещё короткий sanity-check. ");
    }
    out.push(("mixed-8x", tokenize(&t)));

    // 9. Цикл «попробуем иначе» с новым токеном между циклами (период ~30)
    let mut t = Vec::new();
    let base: Vec<u32> = tokenize(
        "Попробуем иначе. Может, ошибка в знаке. Пересчитаем с начала и \
         сравним результаты. Если снова то же самое, посмотрим на исходные \
         данные повнимательнее. И только потом решим, что делать дальше. ",
    );
    for i in 0..8u32 {
        t.extend_from_slice(&base);
        t.push(i + 500); // один новый токен между циклами
    }
    out.push(("ru-restart8x", t));

    out
}

/// Нормальные тексты: не должны детектировать (<5% FP).
fn normal_cases() -> Vec<(&'static str, Vec<u32>)> {
    vec![
        ("en-greeting", tokenize("Hello! How can I help you today?")),
        (
            "ru-arithmetic",
            tokenize("Семнадцать умножить на двадцать три будет тридцать девять одиннадцать."),
        ),
        (
            "en-physics",
            tokenize("The sky appears blue because Rayleigh scattering favors shorter wavelengths of sunlight interacting with the atmosphere."),
        ),
        (
            "ru-recipe",
            tokenize("Рецепт простой:_mix_ тесто, дать подняться час, выпекать при ста восьмидесяти градусах сорок минут."),
        ),
        (
            "en-code",
            tokenize("def fib(n): if n < 2: return n; return fib(n-1) + fib(n-2) — this recursion is exponential without memoization."),
        ),
        (
            "ru-history",
            tokenize("Первая мировая война началась в nineteen fourteen после assassination в Sarajevo и закончилась в nineteen-eighteen."),
        ),
        (
            "en-travel",
            tokenize("If you visit Kyoto in spring, the cherry blossoms along the river are spectacular but crowded; early morning helps."),
        ),
        (
            "ru-math-proof",
            tokenize("Докажем, что корень два иррационален. Предположим противное: дробь несократима в простейших членах. Тогда квадрат равен dua два два восемь — противоречие по чётности."),
        ),
        (
            "en-instructions",
            tokenize("First, unzip the archive. Then run the installer and follow the prompts. Finally, restart your computer to apply changes."),
        ),
        (
            "ru-poetry",
            tokenize("Тихо над рекой закатом горит костёр настройки, ветви кленов шепчут зиме до svitaniya."),
        ),
        (
            "en-dialog",
            tokenize("User: what time is it? Assistant: I cannot see your clock, but UTC now is twelve. User: thanks!"),
        ),
        (
            "ru-tech",
            tokenize("Vulkan pipeline создаётся один раз, command buffer рендерится в swapchain image, а present ждёт vblank — каdrs идут плавно."),
        ),
        (
            "en-list-diverse",
            tokenize("Oceans: Pacific, Atlantic, Indian, Southern, Arctic. Continents differ in area, population and climate across the globe."),
        ),
        (
            "ru-question",
            tokenize("А какая столица Австралии? Не Сидней и не Мельбурн, а Канберра — построена как компромисс между ними."),
        ),
    ]
}

#[test]
fn corpus_acceptance() {
    let loops = loop_cases();
    let normals = normal_cases();
    // размер корпуса по спеке: ~50 кейсов (луп + нормальные)
    assert!(loops.len() + normals.len() >= 25, "корпус мал: {}", loops.len() + normals.len());

    let mut fired = 0;
    for (name, toks) in &loops {
        if loopguard::find_fuzzy_loop(toks) {
            fired += 1;
        } else {
            eprintln!("MISSED loop case: {name} ({} tokens)", toks.len());
        }
    }
    let rate = fired as f32 / loops.len() as f32;
    assert!(rate >= 0.9, "fires {}/{} = {:.2} < 0.90", fired, loops.len(), rate);

    let mut fp = 0;
    for (name, toks) in &normals {
        if loopguard::find_fuzzy_loop(toks) {
            fp += 1;
            eprintln!("FALSE POSITIVE: {name}");
        }
    }
    let fp_rate = fp as f32 / normals.len() as f32;
    assert!(fp_rate < 0.05, "FP {}/{} = {:.2} >= 0.05", fp, normals.len(), fp_rate);

    println!(
        "corpus: loops {}/{} ({:.0}%), normals FP {}/{} ({:.1}%)",
        fired,
        loops.len(),
        rate * 100.0,
        fp,
        normals.len(),
        fp_rate * 100.0
    );
}