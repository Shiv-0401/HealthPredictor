/**
 * Highlights the nav button matching the current path.
 */
(function () {
    var path = window.location.pathname;
    document.querySelectorAll(".nav-btn").forEach(function (link) {
        var href = link.getAttribute("href");
        if (href === path || (href !== "/" && path.startsWith(href))) {
            link.classList.add("btn-accent");
            link.classList.remove("nav-btn");
        }
    });
})();
