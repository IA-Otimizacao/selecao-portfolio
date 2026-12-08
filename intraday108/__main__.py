from .pipeline import LOG, main

if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG.exception("Execução interrompida")
        raise SystemExit(1)
