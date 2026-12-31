use svy_core::*;
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8 * (1. + b.abs()), "{a} != {b}")
}
fn pairs() -> Design {
    Design::new(
        &[1.; 4],
        &[Stage {
            strata: &[0, 0, 1, 1],
            units: &[1, 2, 1, 2],
            fractions: None,
        }],
        Lonely::Error,
    )
    .unwrap()
}
#[test]
fn unconditional_domain() {
    let d = pairs();
    let m = Mean(&[1., 9., 5., 8.]);
    let e = d.taylor(&m, Some(&[true, false, true, false])).unwrap();
    assert_eq!(e.df, 2);
    close(e.point[0], 3.);
    close(e.covariance[0], 2.);
    assert!(d.taylor(&m, Some(&[false; 4])).is_err());
    assert!(d.taylor(&m, Some(&[])).is_err());
}
#[test]
fn nested_fpc_and_reused_labels() {
    let s = Stage {
        strata: &[0; 4],
        units: &[1, 1, 2, 2],
        fractions: Some(&[0.5; 4]),
    };
    let t = Stage {
        strata: &[0; 4],
        units: &[1, 2, 1, 2],
        fractions: Some(&[0.25; 4]),
    };
    let d = Design::new(&[1.; 4], &[s, t], Lonely::Error).unwrap();
    close(
        d.variance(&[1., 3., 4., 8.], 1).unwrap()[0],
        0.5 * 64. + 0.5 * 0.75 * 20.,
    );
}
#[test]
fn singleton_policies() {
    for (mode, expected) in [
        (Lonely::Error, None),
        (Lonely::Certainty, Some(4.)),
        (Lonely::Scaled, Some(8.)),
        (Lonely::Centered, Some(20.)),
    ] {
        let d = Design::new(
            &[1.; 3],
            &[Stage {
                strata: &[0, 0, 1],
                units: &[1, 2, 1],
                fractions: None,
            }],
            mode,
        )
        .unwrap();
        let got = d.variance(&[1., 3., 8.], 1);
        if let Some(x) = expected {
            close(got.unwrap()[0], x)
        } else {
            assert!(got.is_err())
        }
    }
}
#[test]
fn balanced_and_delete_one() {
    let d = pairs();
    let m = Total(&[1., 3., 4., 8.]);
    for method in [
        Method::Brr { fay: 0. },
        Method::Brr { fay: 0.3 },
        Method::JKn,
    ] {
        let reps = d.replicates(method).unwrap();
        assert_eq!(reps.len(), 4);
        close(
            reps.estimate(&m, None, 3, Center::Full).unwrap().covariance[0],
            20.,
        );
    }
    assert!(d.replicates(Method::Brr { fay: 1. }).is_err());
}
#[test]
fn resampling_reproducible() {
    let m = Mean(&[1., 3., 4., 8.]);
    let make = || {
        pairs()
            .replicates(Method::Bootstrap {
                runs: 4096,
                seed: 12,
            })
            .unwrap()
    };
    let a = make().estimate(&m, None, 1, Center::Full).unwrap();
    let b = make().estimate(&m, None, 4, Center::Full).unwrap();
    assert_eq!(a.covariance, b.covariance);
    assert!((a.covariance[0] - 1.25).abs() < 0.06);
}
#[test]
fn supplied_signed_sdr() {
    let y = [1., 3.];
    let w = [1., 1.];
    let r = [-1., 3., 2., 0.];
    let fast = sdr_mean(&y, &w, &r, 2).unwrap();
    close(fast.covariance[0], 10.);
    let slow = Supplied {
        base: &w,
        weights: &r,
        scales: &[2.; 2],
        df: 2,
    }
    .estimate(&Mean(&y), None, 1, Center::Full)
    .unwrap();
    assert_eq!(fast.covariance, slow.covariance);
    assert!(sdr_mean(&y, &[-1., 3.], &r, 2).is_err());
    assert!(sdr_mean(&y, &w, &[1.], 2).is_err());
}
#[test]
fn calibration_controls_and_residuals() {
    let x = [1., 0., 1., 0., 0., 1., 0., 1.];
    let targets = [6., 10.];
    for distance in [Distance::Linear, Distance::Entropy] {
        let cal = Calibration {
            x: &x,
            targets: &targets,
            distance,
        };
        for (a, b) in cal.weights(&[1.; 4]).unwrap().iter().zip([3., 3., 5., 5.]) {
            close(*a, b)
        }
        let e = cal
            .taylor(&pairs(), &Total(&[1., 1., 3., 3.]), None)
            .unwrap();
        close(e.point[0], 36.);
        close(e.covariance[0], 0.);
        let m = Calibrated {
            controls: cal,
            model: Total(&[1., 1., 3., 3.]),
            domain: None,
        };
        close(
            pairs()
                .replicates(Method::JKn)
                .unwrap()
                .estimate(&m, None, 2, Center::Full)
                .unwrap()
                .covariance[0],
            0.,
        );
    }
    assert_eq!(
        poststratify(&[1.; 4], &[0, 0, 1, 1], &targets).unwrap(),
        vec![3., 3., 5., 5.]
    );
    assert!(poststratify(&[1.], &[0], &targets).is_err());
}
#[test]
fn quantile_and_density() {
    let m = Quantile {
        y: &[4., 2., 3., 1.],
        tau: 0.5,
        bandwidth: 1.,
    };
    let e = pairs().taylor(&m, None).unwrap();
    close(e.point[0], 2.);
    let density =
        (1. + 2. * (-0.5_f64).exp() + (-2_f64).exp()) / (2. * std::f64::consts::PI).sqrt();
    close(e.covariance[0], 2. / density.powi(2));
}
#[test]
fn iv_and_ols() {
    let x = [1., 0., 1., 1., 1., 2., 1., 3.];
    let y = [1., 3., 6., 6.];
    let iv = Iv {
        x: &x,
        y: &y,
        z: &x,
        p: 2,
        q: 2,
    };
    let ols = Glm {
        x: &x,
        y: &y,
        p: 2,
        family: Family::Gaussian,
    };
    let a = pairs().taylor(&iv, None).unwrap();
    let b = pairs().taylor(&ols, None).unwrap();
    close(a.point[0], 1.3);
    close(a.point[1], 1.8);
    for (u, v) in a.covariance.iter().zip(b.covariance) {
        close(*u, v);
    }
    assert!(Glm { x: &[1.; 8], ..ols }.fit(&[1.; 4]).is_err());
}
#[test]
fn effects_and_second_order_test() {
    let e = effects(8., 2., 0.5).unwrap();
    close(e.deff, 8.);
    close(e.deft, 2.);
    let t = rao_scott(
        &[2., 2_f64.sqrt()],
        &[1., 0., 0., 2.],
        &[1., 0., 0., 1.],
        10,
    )
    .unwrap();
    close(t.f, 2.);
    close(t.numerator, 1.8);
    close(t.denominator, 18.);
    close(t.p_value, 0.1671180656161822);
    let t = independence(&pairs(), &[0, 0, 1, 1], &[0, 1, 0, 1], None).unwrap();
    close(t.f, 0.);
    close(t.p_value, 1.);
}
#[test]
fn invalid_design() {
    assert!(
        Design::new(
            &[1., 2.],
            &[Stage {
                strata: &[0, 0],
                units: &[1, 2],
                fractions: Some(&[0.1, 0.2])
            }],
            Lonely::Error
        )
        .is_err()
    );
    assert!(Design::new(&[-1., 2.], &[], Lonely::Error).is_err());
}
#[test]
fn shared_qr_matches_refits() {
    let x = [
        1., 0., 1., 1., 1., 2., 1., 3., 1., 4., 1., 5., 1., 6., 1., 7.,
    ];
    let y = [1., 4., 2., 7., 4., 3., 1., 6.];
    let d = Design::new(
        &[1., 2., 4., 2., 1., 1., 3., 1.],
        &[Stage {
            strata: &[0, 0, 0, 0, 1, 1, 1, 1],
            units: &[0, 0, 1, 1, 0, 0, 1, 1],
            fractions: None,
        }],
        Lonely::Error,
    )
    .unwrap();
    let m = Glm {
        x: &x,
        y: &y,
        p: 2,
        family: Family::Gaussian,
    };
    for method in [
        Method::JKn,
        Method::Brr { fay: 0. },
        Method::Bootstrap { runs: 80, seed: 3 },
    ] {
        let reps = d.replicates(method).unwrap();
        let a = reps.ols(&x, &y, 2, None, 3, Center::Full).unwrap();
        let b = reps.estimate(&m, None, 2, Center::Full).unwrap();
        for (u, v) in a
            .covariance
            .iter()
            .chain(&a.point)
            .zip(b.covariance.iter().chain(&b.point))
        {
            close(*u, *v);
        }
    }
}
#[test]
fn multinomial_intercept() {
    let m = Multinomial {
        x: &[1.; 6],
        choice: &[0, 1, 1, 2, 2, 2],
        classes: 3,
        p: 1,
    };
    let b = m.fit(&[1.; 6]).unwrap();
    close(b[0], 2_f64.ln());
    close(b[1], 3_f64.ln());
    let z = m.influence(&[1.; 6], &b).unwrap();
    close(z[0], -1.);
    close(z[2], 0.5);
    close(z[11], 1. / 3.);
}
#[test]
fn overidentified_iv_weight_derivative() {
    let m = Iv {
        x: &[1., 1., 1., 4., 1., 2., 1., 5., 1., 7.],
        y: &[2., 0., 2., 8., 3.],
        z: &[1., 1., 0., 1., 2., 1., 1., 3., 0., 1., 4., 1., 1., 5., 1.],
        p: 2,
        q: 3,
    };
    let w = [1., 3., 2., 5., 4.];
    let b = m.fit(&w).unwrap();
    let z = m.influence(&w, &b).unwrap();
    for i in 0..5 {
        let mut a = w;
        let mut c = w;
        a[i] *= 1.00001;
        c[i] *= 0.99999;
        let plus = m.fit(&a).unwrap();
        let minus = m.fit(&c).unwrap();
        for j in 0..2 {
            assert!(((plus[j] - minus[j]) / 0.00002 - z[2 * i + j]).abs() < 1e-7);
        }
    }
}
#[test]
fn srs_and_contrasts() {
    let d = Design::new(
        &[1.; 4],
        &[Stage {
            strata: &[0; 4],
            units: &[1, 2, 3, 4],
            fractions: None,
        }],
        Lonely::Error,
    )
    .unwrap();
    let m = Mean(&[1., 2., 3., 4.]);
    let e = d.taylor(&m, None).unwrap();
    let s = d.srs_wr(&m, None).unwrap();
    close(s[0], 5. / 12.);
    close(e.design_effects(&s, 0.).unwrap()[0].deff, 1.);
    let t = e.test(&[1.], &[2.], &s).unwrap();
    close(t.f, 0.6);
    close(t.denominator, 3.);
}
#[test]
fn unequal_jkn_and_fpc() {
    let d = Design::new(
        &[1.; 5],
        &[Stage {
            strata: &[1, 1, 1, 2, 2],
            units: &[0, 1, 2, 0, 1],
            fractions: Some(&[0.2, 0.2, 0.2, 0.5, 0.5]),
        }],
        Lonely::Error,
    )
    .unwrap();
    let m = Total(&[2., 3., 7., 3., 9.]);
    let j = d.replicates(Method::JKn).unwrap();
    for c in [Center::Full, Center::Average] {
        close(
            j.estimate(&m, None, 2, c).unwrap().covariance[0],
            d.taylor(&m, None).unwrap().covariance[0],
        );
    }
}
#[test]
fn crossing_raking_margins() {
    let c = Calibration {
        x: &[1., 0., 0., 1., 0., 1., 1., 1., 0., 1., 1., 1.],
        targets: &[100., 40., 20.],
        distance: Distance::Entropy,
    };
    let w = c.weights(&[1.; 4]).unwrap();
    for (a, b) in w.iter().zip([48., 12., 32., 8.]) {
        close(*a, b);
    }
}
