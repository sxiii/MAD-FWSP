use std::io::{self, Write};

fn main() {
    println!("=== Угадай число ===");
    println!("Я загадал число от 1 до 100.");

    let secret = rand_num(1, 100);
    let mut attempts = 0;

    loop {
        print!("Твой guess: ");
        io::stdout().flush().unwrap();

        let mut input = String::new();
        io::stdin().read_line(&mut input).unwrap();

        let guess: i32 = match input.trim().parse() {
            Ok(n) => n,
            Err(_) => {
                println!("Введи целое число, пожалуйста.");
                continue;
            }
        };

        attempts += 1;

        if guess < secret {
            println!("Загаданное число больше! 📈");
        } else if guess > secret {
            println!("Загаданное число меньше! 📉");
        } else {
            println!("🎉 Верно! Число = {}. Ты угадал за {} попыток.", secret, attempts);
            break;
        }
    }
}

fn rand_num(min: i32, max: i32) -> i32 {
    // Простой псевдослучайный генератор без внешних зависимостей
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i32;
    min + (time % (max - min + 1) as i32)
}